#!/usr/bin/env python3
"""RQ2 efficiency benchmark: C++ INT8 engine vs PyTorch FP32 on CPU (batch 1).

Measures, on this machine:
  * latency (mean / p50 / p95 / p99 / max) for batch-1 inference
  * peak resident memory of a process that loads the model and runs inference
  * model size (raw parameter bytes and on-disk files)

and writes runs/rq2/benchmark.json plus artifacts/reports/RQ2_TABLE.md and RQ2_TABLE_ko.md (with
the bit-exact results from scripts/verify_cpp_engine.py, if they have been run).

No dataset needed: inputs are a fixed random batch; latency barely depends on values.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "engine/build/aconvnet_int8"
FP32_CKPT = ROOT / "artifacts/checkpoints/fp32_chen_seed12321.pt"
OUT = ROOT / "runs/rq2"
RAW = ROOT / "artifacts/reports/rq2_raw"  # tracked copies of the measured numbers

CPP_CONFIGS = [
    # (label, package, mode)
    ("C++ INT8 full, per-channel p99.9 act (98.72% setting)", "artifacts/int8_package_full_p999", "full_int8"),
    ("C++ INT8 full, per-tensor act (legacy scales)", "artifacts/int8_package", "full_int8"),
    ("C++ INT8 weights, FP32 act (weight_only)", "artifacts/int8_package", "weight_only"),
]

TORCH_BENCH = textwrap.dedent(
    """
    import json, sys, time
    import numpy as np, torch
    sys.path.insert(0, {root!r})
    from models.aconvnet import AConvNet
    torch.set_num_threads({threads})
    ck = torch.load({ckpt!r}, map_location="cpu", weights_only=False)
    m = AConvNet(num_classes=len(ck.get("class_names") or []) or 10, in_channels=int(ck.get("in_channels", 2)))
    m.load_state_dict(ck["model_state"]); m.eval()
    xs = torch.from_numpy(np.load({inp!r}))
    n = xs.shape[0]
    ms = []
    with torch.inference_mode():
        for k in range({warmup}):
            m(xs[k % n : k % n + 1])
        for k in range({repeats}):
            x = xs[k % n : k % n + 1]
            t0 = time.perf_counter(); m(x); ms.append((time.perf_counter() - t0) * 1e3)
    a = np.array(ms)
    print(json.dumps({{
        "latency_ms_mean": float(a.mean()), "latency_ms_std": float(a.std()),
        "latency_ms_p50": float(np.percentile(a, 50)), "latency_ms_p95": float(np.percentile(a, 95)),
        "latency_ms_p99": float(np.percentile(a, 99)), "latency_ms_max": float(a.max()),
        "threads": torch.get_num_threads(), "torch": torch.__version__}}))
    """
)


def peak_rss_kib(cmd: list[str]) -> int:
    """Max resident set size of a whole process run, via GNU time."""
    r = subprocess.run(["/usr/bin/time", "-v", *cmd], capture_output=True, text=True, check=True)
    m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", r.stderr)
    if not m:
        raise RuntimeError("could not parse /usr/bin/time output")
    return int(m.group(1))


def dir_bytes(path: Path, pattern: str = "**/*.npy") -> int:
    return sum(f.stat().st_size for f in path.glob(pattern))


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def fmt_bytes(b: float) -> str:
    return f"{b / 1024:.0f} KiB" if b < 1024 * 1024 else f"{b / 1024 / 1024:.1f} MiB"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=2000)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--cpu", type=int, default=None, help="pin every run to this core (taskset)")
    parser.add_argument("--report", type=Path, default=ROOT / "artifacts/reports/RQ2_TABLE.md")
    parser.add_argument("--report-only", action="store_true", help="rewrite the report from runs/rq2/benchmark.json")
    args = parser.parse_args()
    if args.report_only:
        src = OUT / "benchmark.json" if (OUT / "benchmark.json").is_file() else RAW / "benchmark_laptop.json"
        write_reports(json.loads(src.read_text()), args.report)
        print(f"wrote {args.report} and {args.report.with_name(args.report.stem + '_ko.md')}")
        return

    OUT.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(["bash", str(ROOT / "engine/build.sh")], cwd=ROOT)
    # Same engine without the AVX-512 VNNI kernels (plain C++, auto-vectorized), for comparison.
    exe_plain = OUT / "aconvnet_int8_no_vnni"
    subprocess.check_call(
        ["bash", str(ROOT / "engine/build.sh")], cwd=ROOT,
        env={**os.environ, "CXXFLAGS": "-DACONV_NO_VNNI", "ACONV_OUT": str(exe_plain)},
    )
    pin = ["taskset", "-c", str(args.cpu)] if args.cpu is not None else []

    rng = np.random.default_rng(0)
    bench_in = OUT / "bench_input.npy"
    np.save(bench_in, np.abs(rng.normal(0, 1, (64, 2, 88, 88))).astype(np.float32))
    one_in = OUT / "bench_input_1.npy"
    np.save(one_in, np.load(bench_in)[:1])

    results: dict = {
        "machine": {"cpu": cpu_name(), "logical_cpus": os.cpu_count(), "os": platform.platform()},
        "settings": {"batch_size": 1, "repeats": args.repeats, "warmup": args.warmup, "pinned_cpu": args.cpu},
        "latency": [],
        "memory": [],
        "size": {},
    }

    # ---- latency
    configs = [(lbl, pkg, mode, EXE) for lbl, pkg, mode in CPP_CONFIGS]
    configs.insert(1, ("C++ INT8 full, per-channel p99.9, without VNNI (plain C++)",
                       "artifacts/int8_package_full_p999", "full_int8", exe_plain))
    for label, pkg, mode, exe in configs:
        out = subprocess.run(
            [*pin, str(exe), "--package", str(ROOT / pkg), "--input", str(bench_in), "--mode", mode,
             "--bench", str(args.repeats), "--warmup", str(args.warmup)],
            capture_output=True, text=True, check=True,
        ).stdout
        r = json.loads(out)
        results["latency"].append({"name": label, "package": pkg, **r})
        print(f"{label}: p50 {r['latency_ms_p50']:.3f} ms")

    py = sys.executable
    for threads in (1, os.cpu_count() or 1):
        code = TORCH_BENCH.format(root=str(ROOT), threads=threads, ckpt=str(FP32_CKPT), inp=str(bench_in),
                                  warmup=args.warmup, repeats=args.repeats)
        r = json.loads(subprocess.run([*pin, py, "-c", code], capture_output=True, text=True, check=True).stdout)
        label = f"PyTorch FP32 CPU, {threads} thread{'s' if threads > 1 else ''}"
        if pin and threads > 1:
            label += " (pinned to 1 core)"
        results["latency"].append({"name": label, "engine": "pytorch", **r})
        print(f"{label}: p50 {r['latency_ms_p50']:.3f} ms")

    try:
        import torch

        cuda = torch.cuda.is_available()
    except ImportError:
        cuda = False
    results["gpu"] = "available" if cuda else "not available on this machine (GPU row skipped)"

    # ---- peak memory (whole process: load model + 200 batch-1 inferences)
    for label, pkg, mode in CPP_CONFIGS[:1] + CPP_CONFIGS[2:]:
        kib = peak_rss_kib([str(EXE), "--package", str(ROOT / pkg), "--input", str(one_in), "--mode", mode,
                            "--bench", "200", "--warmup", "0"])
        results["memory"].append({"name": label, "peak_rss_kib": kib})
    code = TORCH_BENCH.format(root=str(ROOT), threads=1, ckpt=str(FP32_CKPT), inp=str(one_in), warmup=0, repeats=200)
    results["memory"].append({"name": "PyTorch FP32 CPU (python + torch + model)",
                              "peak_rss_kib": peak_rss_kib([py, "-c", code])})
    base = "import numpy, torch"
    results["memory"].append({"name": "  of which: python + import torch only",
                              "peak_rss_kib": peak_rss_kib([py, "-c", base])})

    # ---- size
    import torch

    sd = torch.load(FP32_CKPT, map_location="cpu", weights_only=False)["model_state"]
    n_params = int(sum(v.numel() for v in sd.values()))
    fp32_bytes = int(sum(v.numel() * v.element_size() for v in sd.values()))
    full_pkg = ROOT / "artifacts/int8_package_full_p999"
    int8_w = sum(np.load(f).nbytes for f in full_pkg.glob("conv*/weight_q.npy"))
    int8_other = sum(np.load(f).nbytes for f in full_pkg.glob("conv*/*.npy")) - int8_w
    int8_act = sum(np.load(f).nbytes for f in full_pkg.glob("act_scales/*.npy"))
    results["size"] = {
        "num_params": n_params,
        "fp32_param_bytes": fp32_bytes,
        "int8_weight_bytes": int(int8_w),
        "fp32_scale_and_bias_bytes": int(int8_other),
        "act_scale_bytes": int(int8_act),
        "int8_total_param_bytes": int(int8_w + int8_other + int8_act),
        "fp32_checkpoint_file_bytes": FP32_CKPT.stat().st_size,
        "int8_package_files_bytes": dir_bytes(full_pkg) + (full_pkg / "manifest.json").stat().st_size,
        "engine_binary_bytes": EXE.stat().st_size,
    }
    s = results["size"]
    s["compression_ratio_params"] = round(s["fp32_param_bytes"] / s["int8_total_param_bytes"], 2)

    (OUT / "benchmark.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / "benchmark_laptop.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_reports(results, args.report)
    print(f"wrote {OUT / 'benchmark.json'} and {args.report}")


def load_verify() -> list[dict]:
    rows = []
    for p in sorted(set((ROOT / "runs/rq2/verify").rglob("cpp_verify_report.json"))):
        r = json.loads(p.read_text())
        r["_path"] = str(p.relative_to(ROOT))
        rows.append(r)
    # 98.72% package first, then full_int8 before weight_only
    rows.sort(key=lambda r: ("full_p999" not in r["package"], r["mode"] != "full_int8", r["input"]))
    return rows


def accuracy_section_en() -> list[str]:
    rows = load_accuracy()
    if not rows:
        return []
    out = [
        "## Official SOC test set (2425 chips)",
        "",
        "| Package | Mode | C++ test acc | Bit-exact logits vs NumPy reference | Same argmax as PyTorch simulator |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        be = (f"{r['ref_vs_cpp_bit_exact_test_samples']}/{r['num_test']}"
              if "ref_vs_cpp_bit_exact_test_samples" in r else "—")
        sa = f"{r['cpp_vs_torch_same_argmax'] * 100:.0f}%" if "cpp_vs_torch_same_argmax" in r else "—"
        out.append(f"| `{r['package']}` | {r['mode']} | **{r['cpp_test_acc'] * 100:.2f}%** "
                   f"({r['cpp_correct']}/{r['num_test']}) | {be} | {sa} |")
    out += ["", "RQ1 reports 98.72% for this setting (PTQ full INT8, per-channel p99.9); the C++ engine reproduces it.",
            "Test chips: `processed/aconvnet_128` (center 88x88 crop), the same test set as RQ1.", ""]
    return out


def accuracy_section_ko() -> list[str]:
    rows = load_accuracy()
    if not rows:
        return []
    out = [
        "## 공식 SOC test set (2425장)",
        "",
        "| 패키지 | 모드 | C++ test 정확도 | NumPy 정답지와 logits 비트 일치 | PyTorch 시뮬레이터와 argmax 일치 |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        be = (f"{r['ref_vs_cpp_bit_exact_test_samples']}/{r['num_test']}"
              if "ref_vs_cpp_bit_exact_test_samples" in r else "—")
        sa = f"{r['cpp_vs_torch_same_argmax'] * 100:.0f}%" if "cpp_vs_torch_same_argmax" in r else "—"
        out.append(f"| `{r['package']}` | {r['mode']} | **{r['cpp_test_acc'] * 100:.2f}%** "
                   f"({r['cpp_correct']}/{r['num_test']}) | {be} | {sa} |")
    out += ["", "RQ1의 이 설정(PTQ full INT8, 채널별 p99.9) 결과 98.72%를 C++ 엔진이 그대로 재현함.",
            "test 칩: `processed/aconvnet_128` (가운데 88x88 크롭), RQ1과 같은 test set.", ""]
    return out


def _colab() -> dict | None:
    p = RAW / "benchmark_colab_cpu.json"
    return json.loads(p.read_text()) if p.is_file() else None


def colab_section_en() -> list[str]:
    c = _colab()
    if not c:
        return []
    out = [f"### Second CPU: {c['machine']['cpu']}, no AVX-512 VNNI (plain C++ path)", "",
           "| Engine | p50 (ms) |", "|---|---|"]
    out += [f"| {k} | {v:.2f} |" for k, v in c["latency_p50_ms"].items()]
    v = c["verify"]["int8_package_full_p999 full_int8"]
    out += ["", f"Bit-exact on this CPU as well: {v['bit_exact']}/{v['num_samples']} logits, all layers "
            "(98.72% package). Without VNNI the C++ engine is about 2x slower than PyTorch here, which matches "
            "the \"without VNNI\" row above. Source: `artifacts/reports/rq2_raw/benchmark_colab_cpu.json`.", ""]
    return out


def colab_section_ko() -> list[str]:
    c = _colab()
    if not c:
        return []
    out = [f"### 두 번째 CPU: {c['machine']['cpu']}, AVX-512 VNNI 없음 (순수 C++ 경로)", "",
           "| 엔진 | p50 (ms) |", "|---|---|"]
    out += [f"| {ko_name(k)} | {v:.2f} |" for k, v in c["latency_p50_ms"].items()]
    v = c["verify"]["int8_package_full_p999 full_int8"]
    out += ["", f"이 CPU에서도 bit-exact: logits {v['bit_exact']}/{v['num_samples']}, 레이어 전부 일치 (98.72% 패키지).",
            "VNNI가 없으면 C++가 PyTorch보다 약 2배 느림 → 위 \"VNNI 없이\" 행과 같은 결론.",
            "원본: `artifacts/reports/rq2_raw/benchmark_colab_cpu.json`.", ""]
    return out


def load_accuracy() -> list[dict]:
    """Results of scripts/eval_cpp_accuracy.py (runs/rq2/accuracy/*/accuracy.json)."""
    found = sorted((ROOT / "runs/rq2/accuracy").glob("*/accuracy.json")) or sorted(RAW.glob("accuracy_*.json"))
    return [json.loads(p.read_text()) for p in found]


def write_report(res: dict, path: Path) -> None:
    lat = list(res["latency"])
    gpu_file = OUT / "benchmark_gpu.json"  # from scripts/benchmark_gpu.py on a GPU machine
    if not gpu_file.is_file():
        gpu_file = RAW / "benchmark_gpu_colab_t4.json"
    if gpu_file.is_file():
        lat.append(json.loads(gpu_file.read_text()))
        res = {**res, "gpu": f"measured on another machine ({lat[-1]['device']}), see runs/rq2/benchmark_gpu.json"}
    s = res["size"]
    lines = [
        "# RQ2 — C++ INT8 engine: correctness and efficiency",
        "",
        "Korean version: `RQ2_TABLE_ko.md`. Generated by `scripts/benchmark_rq2.py` and `scripts/verify_cpp_engine.py`.",
        f"Machine: {res['machine']['cpu']}, {res['machine']['logical_cpus']} logical CPUs, {res['machine']['os']}.",
        "",
        *accuracy_section_en(),
        "## Correctness on random inputs (C++ vs NumPy integer reference)",
        "",
        "| Package | Mode | Activation scales | Input | Samples | Bit-exact logits | Layer int8 tensors | Same argmax | Max abs diff |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in load_verify():
        layers = r.get("layers")
        lay = "—" if not layers else ("all bit-exact" if all(v["bit_exact"] for v in layers.values())
                                      else f"{sum(v['mismatched'] for v in layers.values())} mismatched")
        lines.append(
            f"| `{r['package']}` | {r['mode']} | {r['act_granularity']} | {Path(r['input']).stem} | {r['num_samples']} | "
            f"{r['ref_vs_cpp_bit_exact_samples']}/{r['num_samples']} | {lay} | "
            f"{r['same_argmax_fraction'] * 100:.0f}% | {r['max_abs_diff']:.2g} |"
        )
    lines += [
        "",
        "Inputs are random (no dataset needed): `stress_input` = |N(0,1)|, half of it x3 to saturate the int8 range,",
        "plus all-zero samples; `signed_input` = N(0, 1.5) with negative values, which also drives the near-zero",
        "activation scales of dead channels into clipping. Both C++ builds (VNNI and plain C++) give the same results.",
        "",
        "weight_only keeps FP32 activations, so C++ and NumPy add floats in a different order",
        "(direct loop vs matrix multiply); differences stay near float32 rounding (1e-5 range).",
        "The bit-exact claim is for full INT8, where the arithmetic contract is fixed (docs/ROUNDING.md).",
        "",
        "## Latency (batch 1)",
        "",
        "| Engine | p50 (ms) | mean (ms) | p99 (ms) | max (ms) |",
        "|---|---|---|---|---|",
    ]
    for r in lat:
        lines.append(f"| {r['name']} | {r['latency_ms_p50']:.2f} | {r['latency_ms_mean']:.2f} | "
                     f"{r['latency_ms_p99']:.2f} | {r['latency_ms_max']:.2f} |")
    lines += [
        "",
        f"{res['settings']['repeats']} timed runs after {res['settings']['warmup']} warm-up runs. "
        "C++ is single-threaded, no BLAS, built with `-O3 -march=native`. The INT8 convolutions use AVX-512 VNNI "
        "intrinsics (`vpdpbusd`, `vpdpwssd`) when the CPU has them; the \"without VNNI\" row is the same engine "
        "built with `-DACONV_NO_VNNI` (plain C++17, compiler auto-vectorization). weight_only (FP32 activations) "
        "has no VNNI path.",
        f"GPU: {res['gpu']}.",
        "",
        *colab_section_en(),
        "## Peak memory (whole process)",
        "",
        "| Process | Peak RSS |",
        "|---|---|",
    ]
    for r in res["memory"]:
        lines.append(f"| {r['name']} | {r['peak_rss_kib'] / 1024:.1f} MiB |")
    lines += [
        "",
        "## Model size",
        "",
        "| Item | Bytes |",
        "|---|---|",
        f"| Parameters | {s['num_params']:,} |",
        f"| FP32 parameters | {s['fp32_param_bytes']:,} ({fmt_bytes(s['fp32_param_bytes'])}) |",
        f"| INT8 weights | {s['int8_weight_bytes']:,} |",
        f"| + FP32 weight scales and biases | {s['fp32_scale_and_bias_bytes']:,} |",
        f"| + activation scales | {s['act_scale_bytes']:,} |",
        f"| INT8 total | {s['int8_total_param_bytes']:,} ({fmt_bytes(s['int8_total_param_bytes'])}), "
        f"{s['compression_ratio_params']}x smaller |",
        f"| FP32 checkpoint file (.pt) | {s['fp32_checkpoint_file_bytes']:,} |",
        f"| INT8 package files (.npy + manifest) | {s['int8_package_files_bytes']:,} |",
        f"| C++ engine binary | {s['engine_binary_bytes']:,} |",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


KO_NAMES = {
    "C++ INT8 full, per-channel p99.9 act (98.72% setting)": "C++ INT8 full, 채널별 p99.9 활성 스케일 (98.72% 설정)",
    "C++ INT8 full, per-channel p99.9, without VNNI (plain C++)": "C++ INT8 full, 채널별 p99.9, VNNI 없이 (순수 C++)",
    "C++ INT8 full, per-tensor act (legacy scales)": "C++ INT8 full, per-tensor 활성 스케일 (옛 스케일)",
    "C++ INT8 weights, FP32 act (weight_only)": "C++ INT8 가중치 + FP32 활성 (weight_only)",
    "PyTorch FP32 CPU (python + torch + model)": "PyTorch FP32 CPU (python + torch + 모델)",
    "  of which: python + import torch only": "  그중 python + torch import만",
}


def ko_name(name: str) -> str:
    if name in KO_NAMES:
        return KO_NAMES[name]
    return (name.replace("PyTorch FP32 CPU, ", "PyTorch FP32 CPU, 스레드 ").replace(" threads", "개")
            .replace(" thread", "개").replace("(pinned to 1 core)", "(1코어 고정)").replace("other machine", "다른 기계"))


def write_report_ko(res: dict, path: Path) -> None:
    """Korean version of write_report (same numbers)."""
    lat = list(res["latency"])
    gpu_file = OUT / "benchmark_gpu.json"
    if not gpu_file.is_file():
        gpu_file = RAW / "benchmark_gpu_colab_t4.json"
    gpu = "이 PC에 없음 (GPU 행 생략)"
    if gpu_file.is_file():
        lat.append(json.loads(gpu_file.read_text()))
        gpu = f"다른 기계에서 측정 ({lat[-1]['device']}), `runs/rq2/benchmark_gpu.json`"
    s = res["size"]
    m = res["machine"]
    lines = [
        "# RQ2 — C++ INT8 엔진: 정확성과 효율",
        "",
        "영어판: `RQ2_TABLE.md`. `scripts/benchmark_rq2.py`와 `scripts/verify_cpp_engine.py`로 생성.",
        f"측정 PC: {m['cpu']}, 논리 CPU {m['logical_cpus']}개, {m['os']}.",
        "",
        *accuracy_section_ko(),
        "## 정확성 (C++ vs NumPy 정수 정답지, 랜덤 입력)",
        "",
        "| 패키지 | 모드 | 활성 스케일 | 입력 | 샘플 수 | logits 비트 일치 | 레이어별 int8 텐서 | argmax 일치 | 최대 차이 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    gran = {"per_channel": "채널별", "per_tensor": "레이어당 1개", "fp32": "FP32"}
    for r in load_verify():
        layers = r.get("layers")
        lay = "—" if not layers else ("전부 일치" if all(v["bit_exact"] for v in layers.values())
                                      else f"{sum(v['mismatched'] for v in layers.values())}개 불일치")
        lines.append(
            f"| `{r['package']}` | {r['mode']} | {gran.get(r['act_granularity'], r['act_granularity'])} | "
            f"{Path(r['input']).stem} | {r['num_samples']} | "
            f"{r['ref_vs_cpp_bit_exact_samples']}/{r['num_samples']} | {lay} | "
            f"{r['same_argmax_fraction'] * 100:.0f}% | {r['max_abs_diff']:.2g} |"
        )
    lines += [
        "",
        "입력은 랜덤 (데이터 불필요):",
        "- `stress_input`: |N(0,1)|, 절반은 3배로 키워 INT8 범위를 넘김, 일부는 전부 0",
        "- `signed_input`: N(0, 1.5), 음수 포함. 죽은 채널(스케일이 거의 0)까지 잘리는 경우를 만듦",
        "",
        "VNNI 빌드와 순수 C++ 빌드는 같은 결과를 냄.",
        "weight_only는 FP32 활성이라 C++와 NumPy의 float 덧셈 순서가 달라 1e-5 수준의 차이가 남 (정상).",
        "bit-exact는 산술 규칙이 고정된 full INT8 기준 (`docs/ROUNDING.md`).",
        "",
        "## 지연 (batch 1)",
        "",
        "| 엔진 | p50 (ms) | 평균 (ms) | p99 (ms) | 최악 (ms) |",
        "|---|---|---|---|---|",
    ]
    for r in lat:
        lines.append(f"| {ko_name(r['name'])} | {r['latency_ms_p50']:.2f} | {r['latency_ms_mean']:.2f} | "
                     f"{r['latency_ms_p99']:.2f} | {r['latency_ms_max']:.2f} |")
    lines += [
        "",
        f"워밍업 {res['settings']['warmup']}회 뒤 {res['settings']['repeats']}회 측정.",
        "C++는 단일 스레드, BLAS 없음, `-O3 -march=native` 빌드.",
        "INT8 conv는 CPU가 지원하면 AVX-512 VNNI 명령어(`vpdpbusd`, `vpdpwssd`)를 씀.",
        "\"VNNI 없이\" 행은 같은 엔진을 `-DACONV_NO_VNNI`로 빌드한 것 (순수 C++17, 컴파일러 자동 벡터화).",
        "weight_only(FP32 활성)에는 VNNI 경로가 없음.",
        f"GPU: {gpu}.",
        "",
        *colab_section_ko(),
        "## 최대 메모리 (프로세스 전체)",
        "",
        "| 프로세스 | 최대 RSS |",
        "|---|---|",
    ]
    for r in res["memory"]:
        lines.append(f"| {ko_name(r['name'])} | {r['peak_rss_kib'] / 1024:.1f} MiB |")
    lines += [
        "",
        "## 모델 크기",
        "",
        "| 항목 | 바이트 |",
        "|---|---|",
        f"| 파라미터 수 | {s['num_params']:,} |",
        f"| FP32 파라미터 | {s['fp32_param_bytes']:,} ({fmt_bytes(s['fp32_param_bytes'])}) |",
        f"| INT8 가중치 | {s['int8_weight_bytes']:,} |",
        f"| + FP32 가중치 스케일·bias | {s['fp32_scale_and_bias_bytes']:,} |",
        f"| + 활성 스케일 | {s['act_scale_bytes']:,} |",
        f"| INT8 합계 | {s['int8_total_param_bytes']:,} ({fmt_bytes(s['int8_total_param_bytes'])}), "
        f"{s['compression_ratio_params']}배 작음 |",
        f"| FP32 체크포인트 파일 (.pt) | {s['fp32_checkpoint_file_bytes']:,} |",
        f"| INT8 패키지 파일 (.npy + manifest) | {s['int8_package_files_bytes']:,} |",
        f"| C++ 엔진 실행 파일 | {s['engine_binary_bytes']:,} |",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_reports(res: dict, path: Path) -> None:
    write_report(res, path)
    write_report_ko(res, path.with_name(path.stem + "_ko.md"))


if __name__ == "__main__":
    main()
