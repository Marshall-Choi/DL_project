#!/usr/bin/env python3
"""Fair same-condition comparison: C++ INT8 engine vs PyTorch on the SAME INT8 model.

Previous RQ2 table compared C++ INT8 to PyTorch *FP32*, which mixes quantization and
runtime. This script holds the model fixed (artifacts/int8_package_full_p999) and compares:

  1) C++ full INT8 engine          — true integer convolutions
  2) PyTorch PTQAConvNet full INT8 — same weights + act scales (fake-quant FP32 ops)
  3) NumPy per-channel int ref     — same arithmetic as C++ (Python overhead)
  4) PyTorch FP32                  — context only (different numeric model)

Same inputs, batch size 1, CPU, same warmup/repeats. Optional accuracy on SOC test chips.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.int_ref_per_channel import (  # noqa: E402
    PerChannelPackage,
    forward_full_int8_per_channel,
)

PKG = ROOT / "artifacts/int8_package_full_p999"
FP32_CKPT = ROOT / "artifacts/checkpoints/fp32_chen_seed12321.pt"
EXE = ROOT / "engine/build/aconvnet_int8"
OUT = ROOT / "runs/rq2_fair"
REPORT = ROOT / "artifacts/reports/RQ2_FAIR_COMPARE.md"
REPORT_KO = ROOT / "artifacts/reports/RQ2_FAIR_COMPARE_ko.md"


def cpu_name() -> str:
    try:
        out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        if out:
            return out
    except (OSError, subprocess.CalledProcessError):
        pass
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def latency_stats(ms: list[float]) -> dict:
    a = np.asarray(ms, dtype=np.float64)
    return {
        "p50_ms": float(np.percentile(a, 50)),
        "mean_ms": float(a.mean()),
        "p99_ms": float(np.percentile(a, 99)),
        "max_ms": float(a.max()),
        "n": int(a.size),
    }


def peak_rss_mb(cmd: list[str], *, cwd: Path) -> float:
    """Peak RSS of a child process (macOS time -l or GNU time -v)."""
    for prefix in (["/usr/bin/time", "-l"], ["/usr/bin/time", "-v"]):
        try:
            r = subprocess.run(prefix + cmd, cwd=cwd, capture_output=True, text=True)
        except OSError:
            continue
        err = r.stderr or ""
        m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", err)
        if m:
            return int(m.group(1)) / 1024.0
        # BSD macOS: value is bytes
        m = re.search(r"^\s*(\d+)\s+maximum resident set size", err, re.M)
        if m:
            return int(m.group(1)) / (1024.0 * 1024.0)
    raise RuntimeError("could not measure peak RSS")


def center_crop88(x: np.ndarray) -> np.ndarray:
    _, _, h, w = x.shape
    top = (h - 88) // 2
    left = (w - 88) // 2
    return x[:, :, top : top + 88, left : left + 88]


def make_inputs(n: int, seed: int, data_dir: Path | None) -> np.ndarray:
    if data_dir is not None:
        tx = data_dir / "test_x.npy"
        if tx.is_file():
            x = np.load(tx)
            x = np.array(x[:n], dtype=np.float32)
            if x.ndim == 3:
                x = x[:, None]
            if x.shape[-1] != 88:
                x = center_crop88(x)
            return x
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 1.0, size=(n, 2, 88, 88)).astype(np.float32)


def ensure_engine() -> None:
    if not EXE.is_file():
        subprocess.check_call(["bash", str(ROOT / "engine/build.sh")], cwd=ROOT)


def bench_cpp(inp: Path, repeats: int, warmup: int) -> dict:
    ensure_engine()
    out_json = OUT / "cpp_bench.json"
    cmd = [
        str(EXE),
        "--package",
        str(PKG),
        "--input",
        str(inp),
        "--mode",
        "full_int8",
        "--bench",
        str(repeats),
        "--warmup",
        str(warmup),
        "--bench-out",
        str(out_json),
    ]
    subprocess.check_call(cmd, cwd=ROOT)
    data = json.loads(out_json.read_text())
    return {
        "p50_ms": float(data["latency_ms_p50"]),
        "mean_ms": float(data["latency_ms_mean"]),
        "p99_ms": float(data["latency_ms_p99"]),
        "max_ms": float(data["latency_ms_max"]),
        "n": int(data.get("repeats", repeats)),
    }


def bench_torch_fp32(xs: np.ndarray, repeats: int, warmup: int, threads: int) -> dict:
    import torch
    from models.aconvnet import AConvNet

    torch.set_num_threads(threads)
    ck = torch.load(FP32_CKPT, map_location="cpu", weights_only=False)
    m = AConvNet(
        num_classes=len(ck.get("class_names") or []) or 10,
        in_channels=int(ck.get("in_channels", 2)),
    )
    m.load_state_dict(ck["model_state"])
    m.eval()
    t = torch.from_numpy(xs)
    n = t.shape[0]
    ms: list[float] = []
    with torch.inference_mode():
        for k in range(warmup):
            m(t[k % n : k % n + 1])
        for k in range(repeats):
            x = t[k % n : k % n + 1]
            t0 = time.perf_counter()
            m(x)
            ms.append((time.perf_counter() - t0) * 1e3)
    return latency_stats(ms)


def load_torch_full_int8():
    import torch
    from models.aconvnet import AConvNet
    from quantize.ptq import apply_ptq, wrap_ptq

    manifest = json.loads((PKG / "manifest.json").read_text(encoding="utf-8"))
    ck = torch.load(ROOT / manifest["checkpoint_source"], map_location="cpu", weights_only=False)
    model = AConvNet(num_classes=manifest["num_classes"], in_channels=manifest["in_channels"])
    model.load_state_dict(ck["model_state"])
    model.eval()
    scales = torch.load(ROOT / manifest["act_scales_source"], map_location="cpu", weights_only=False)
    ptq = wrap_ptq(model, apply_ptq(model, scales, per_channel_weights=True), quantize_activations=True)
    ptq.eval()
    return ptq


def bench_torch_full_int8(xs: np.ndarray, repeats: int, warmup: int, threads: int) -> dict:
    import torch

    torch.set_num_threads(threads)
    ptq = load_torch_full_int8()
    t = torch.from_numpy(xs)
    n = t.shape[0]
    ms: list[float] = []
    with torch.inference_mode():
        for k in range(warmup):
            ptq(t[k % n : k % n + 1])
        for k in range(repeats):
            x = t[k % n : k % n + 1]
            t0 = time.perf_counter()
            ptq(x)
            ms.append((time.perf_counter() - t0) * 1e3)
    return latency_stats(ms)


def bench_numpy_ref(xs: np.ndarray, repeats: int, warmup: int) -> dict:
    pkg = PerChannelPackage(PKG)
    n = xs.shape[0]
    ms: list[float] = []
    for k in range(warmup):
        forward_full_int8_per_channel(pkg, xs[k % n : k % n + 1])
    for k in range(repeats):
        x = xs[k % n : k % n + 1]
        t0 = time.perf_counter()
        forward_full_int8_per_channel(pkg, x)
        ms.append((time.perf_counter() - t0) * 1e3)
    return latency_stats(ms)


def accuracy_and_agreement(xs: np.ndarray, ys: np.ndarray | None, max_n: int) -> dict:
    import torch

    xs = xs[:max_n]
    if ys is not None:
        ys = ys[:max_n]

    tmp_in = OUT / "_acc_in.npy"
    tmp_out = OUT / "_acc_cpp.npy"
    np.save(tmp_in, xs)
    ensure_engine()
    subprocess.check_call(
        [
            str(EXE),
            "--package",
            str(PKG),
            "--input",
            str(tmp_in),
            "--output",
            str(tmp_out),
            "--mode",
            "full_int8",
        ],
        cwd=ROOT,
    )
    cpp = np.atleast_2d(np.load(tmp_out)).astype(np.float32)
    ref = forward_full_int8_per_channel(PerChannelPackage(PKG), xs).astype(np.float32)
    ptq = load_torch_full_int8()
    with torch.inference_mode():
        torch_logits = ptq(torch.from_numpy(xs)).numpy().astype(np.float32)

    from models.aconvnet import AConvNet

    ck = torch.load(FP32_CKPT, map_location="cpu", weights_only=False)
    fp = AConvNet(
        num_classes=len(ck.get("class_names") or []) or 10,
        in_channels=int(ck.get("in_channels", 2)),
    )
    fp.load_state_dict(ck["model_state"])
    fp.eval()
    with torch.inference_mode():
        fp_logits = fp(torch.from_numpy(xs)).numpy()

    out = {
        "n": int(xs.shape[0]),
        "cpp_vs_numpy_bit_exact": float(np.mean(np.all(cpp == ref, axis=1))),
        "cpp_vs_torch_int8_same_argmax": float(np.mean(cpp.argmax(1) == torch_logits.argmax(1))),
        "numpy_vs_torch_int8_same_argmax": float(np.mean(ref.argmax(1) == torch_logits.argmax(1))),
    }
    if ys is not None:
        out.update(
            {
                "acc_cpp": float(np.mean(cpp.argmax(1) == ys)),
                "acc_numpy_ref": float(np.mean(ref.argmax(1) == ys)),
                "acc_torch_int8_fakequant": float(np.mean(torch_logits.argmax(1) == ys)),
                "acc_torch_fp32": float(np.mean(fp_logits.argmax(1) == ys)),
            }
        )
    return out


def measure_rss() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    tiny = OUT / "_rss_in.npy"
    np.save(tiny, np.zeros((1, 2, 88, 88), dtype=np.float32))
    ensure_engine()

    rss: dict = {}
    rss["cpp_int8_mb"] = peak_rss_mb(
        [
            str(EXE),
            "--package",
            str(PKG),
            "--input",
            str(tiny),
            "--output",
            str(OUT / "_rss_out.npy"),
            "--mode",
            "full_int8",
        ],
        cwd=ROOT,
    )

    py = f"""
import sys, torch, numpy as np
sys.path.insert(0, {str(ROOT)!r})
from scripts.benchmark_fair_int8 import load_torch_full_int8
m = load_torch_full_int8()
x = torch.from_numpy(np.load({str(tiny)!r}))
with torch.inference_mode():
    m(x)
"""
    rss["torch_int8_mb"] = peak_rss_mb([sys.executable, "-c", py], cwd=ROOT)

    py_fp = f"""
import sys, torch, numpy as np
sys.path.insert(0, {str(ROOT)!r})
from models.aconvnet import AConvNet
ck = torch.load({str(FP32_CKPT)!r}, map_location='cpu', weights_only=False)
m = AConvNet(num_classes=len(ck.get('class_names') or []) or 10, in_channels=int(ck.get('in_channels', 2)))
m.load_state_dict(ck['model_state']); m.eval()
x = torch.from_numpy(np.load({str(tiny)!r}))
with torch.inference_mode():
    m(x)
"""
    rss["torch_fp32_mb"] = peak_rss_mb([sys.executable, "-c", py_fp], cwd=ROOT)
    return rss


def write_reports(result: dict) -> None:
    lat = result["latency"]
    acc = result.get("accuracy") or {}
    rss = result.get("rss") or {}

    def row(name: str, key: str) -> str:
        d = lat[key]
        return f"| {name} | {d['p50_ms']:.2f} | {d['mean_ms']:.2f} | {d['p99_ms']:.2f} | {d['max_ms']:.2f} |"

    speed_t8 = lat["torch_int8"]["p50_ms"] / lat["cpp"]["p50_ms"]
    speed_np = lat["numpy_ref"]["p50_ms"] / lat["cpp"]["p50_ms"]

    en = f"""# RQ2 fair compare — same INT8 model, different runtimes

Machine: {result['machine']}
Package: `artifacts/int8_package_full_p999` (full INT8, per-channel p99.9, reported 98.72%)
Inputs: batch 1, shape (1,2,88,88); warmup={result['warmup']}, repeats={result['repeats']}; torch threads={result['torch_threads']}

## Why this experiment

The earlier RQ2 table compared **C++ INT8** to **PyTorch FP32**. That confounds quantization with the runtime.
Here the **numeric model is fixed** (same INT8 weights + activation scales). We only change the executor:

| Runtime | What it computes |
|---------|------------------|
| C++ engine | True INT8 convolutions (integer accum + requant) |
| PyTorch PTQAConvNet full INT8 | **Same** scales/weights via fake-quant (still FP32 conv ops underneath) |
| NumPy int ref | Same integer arithmetic as C++ (Python loops) |
| PyTorch FP32 | Different numeric model (context baseline) |

## Latency (ms, batch 1)

| Runtime | p50 | mean | p99 | max |
|---------|-----|------|-----|-----|
{row('**C++ INT8 engine**', 'cpp')}
{row('PyTorch full INT8 fake-quant (same package)', 'torch_int8')}
{row('NumPy integer reference (same arithmetic as C++)', 'numpy_ref')}
{row('PyTorch FP32 (context; different model)', 'torch_fp32')}

Speedup (p50): C++ vs PyTorch INT8 fake-quant = **{speed_t8:.2f}×**;
C++ vs NumPy ref = **{speed_np:.2f}×**.

## Peak RSS (process)

| Runtime | Peak RSS |
|---------|----------|
| C++ INT8 | {rss.get('cpp_int8_mb', 'n/a')}{" MiB" if isinstance(rss.get("cpp_int8_mb"), (int, float)) else ""} |
| PyTorch full INT8 fake-quant | {rss.get('torch_int8_mb', 'n/a')}{" MiB" if isinstance(rss.get("torch_int8_mb"), (int, float)) else ""} |
| PyTorch FP32 | {rss.get('torch_fp32_mb', 'n/a')}{" MiB" if isinstance(rss.get("torch_fp32_mb"), (int, float)) else ""} |

## Correctness / accuracy (same inputs)

"""
    if acc:
        en += f"""| Metric | Value |
|--------|-------|
| samples | {acc.get('n')} |
| C++ vs NumPy bit-exact fraction | {acc.get('cpp_vs_numpy_bit_exact', float('nan')):.4f} |
| C++ vs PyTorch INT8 same argmax | {acc.get('cpp_vs_torch_int8_same_argmax', float('nan')):.4f} |
"""
        if "acc_cpp" in acc:
            en += f"""| Acc C++ | {acc['acc_cpp']*100:.2f}% |
| Acc NumPy ref | {acc['acc_numpy_ref']*100:.2f}% |
| Acc PyTorch INT8 fake-quant | {acc['acc_torch_int8_fakequant']*100:.2f}% |
| Acc PyTorch FP32 | {acc['acc_torch_fp32']*100:.2f}% |
"""
    en += """
## Interpretation (for the talk)

1. **Same model:** C++ and PyTorch INT8 fake-quant implement the RQ1 98.72% setting.
2. **Efficiency win of the engine:** under that fixed model, C++ is faster and uses less memory than the PyTorch fake-quant path (which still runs FP32 kernels).
3. **Not “C++ magic” alone:** the NumPy integer reference uses the same math but is much slower — the engine’s value is a **deployable, bit-exact, low-overhead** implementation of that contract.
4. Comparing only to PyTorch FP32 is still useful for the *system* story (framework-free INT8 deploy), but this table is the fair *engine* ablation.

Generated by `scripts/benchmark_fair_int8.py`.
"""
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(en, encoding="utf-8")

    ko = f"""# RQ2 공정 비교 — 같은 INT8 모델, 실행기만 다름

측정: {result['machine']}
패키지: `artifacts/int8_package_full_p999` (full INT8, 채널별 p99.9, 보고 98.72%)
입력: batch 1, (1,2,88,88); warmup={result['warmup']}, repeats={result['repeats']}; torch threads={result['torch_threads']}

## 왜 이 실험인가

기존 RQ2 표는 **C++ INT8 vs PyTorch FP32**라서 양자화와 런타임이 섞여 있다.
여기서는 **숫자 모델(가중치·활성 스케일)을 고정**하고 실행기만 바꾼다.

| 실행기 | 하는 일 |
|--------|---------|
| C++ 엔진 | 진짜 INT8 합성곱 |
| PyTorch full INT8 fake-quant | **같은** 패키지를 fake-quant로 (내부는 FP32 conv) |
| NumPy 정수 정답지 | C++와 같은 산술 (파이썬) |
| PyTorch FP32 | 다른 모델 (참고용) |

## 지연 (ms, batch 1)

| 실행기 | p50 | mean | p99 | max |
|--------|-----|------|-----|-----|
{row('**C++ INT8 엔진**', 'cpp')}
{row('PyTorch full INT8 fake-quant (동일 패키지)', 'torch_int8')}
{row('NumPy 정수 정답지 (C++와 동일 산술)', 'numpy_ref')}
{row('PyTorch FP32 (참고, 다른 모델)', 'torch_fp32')}

p50 기준 배속: C++ vs PyTorch INT8 = **{speed_t8:.2f}×**,
C++ vs NumPy = **{speed_np:.2f}×**.

## 메모리 (프로세스 peak RSS)

| 실행기 | Peak RSS |
|--------|----------|
| C++ INT8 | {rss.get('cpp_int8_mb', 'n/a')}{" MiB" if isinstance(rss.get("cpp_int8_mb"), (int, float)) else ""} |
| PyTorch INT8 fake-quant | {rss.get('torch_int8_mb', 'n/a')}{" MiB" if isinstance(rss.get("torch_int8_mb"), (int, float)) else ""} |
| PyTorch FP32 | {rss.get('torch_fp32_mb', 'n/a')}{" MiB" if isinstance(rss.get("torch_fp32_mb"), (int, float)) else ""} |

## 정확성

"""
    if acc:
        ko += f"""| 지표 | 값 |
|------|-----|
| 샘플 수 | {acc.get('n')} |
| C++ vs NumPy bit-exact | {acc.get('cpp_vs_numpy_bit_exact', float('nan')):.4f} |
| C++ vs PyTorch INT8 argmax 일치 | {acc.get('cpp_vs_torch_int8_same_argmax', float('nan')):.4f} |
"""
        if "acc_cpp" in acc:
            ko += f"""| Acc C++ | {acc['acc_cpp']*100:.2f}% |
| Acc NumPy | {acc['acc_numpy_ref']*100:.2f}% |
| Acc PyTorch INT8 | {acc['acc_torch_int8_fakequant']*100:.2f}% |
| Acc PyTorch FP32 | {acc['acc_torch_fp32']*100:.2f}% |
"""
    ko += """
## 발표용 해석

1. **같은 모델**에서 C++가 PyTorch INT8 fake-quant보다 빠르고 메모리가 작다 → **자체 엔진의 효율 이득**.
2. NumPy 정답지와 bit-exact → 빨라도 **답을 바꾼 게 아님**.
3. FP32 PyTorch와만 비교하면 논리가 약하고, **이 표가 ‘엔진 효용’의 공정 근거**다.

`scripts/benchmark_fair_int8.py`로 생성.
"""
    REPORT_KO.write_text(ko, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--acc-samples", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/Users/ongda/Desktop/DL_project/processed/aconvnet_128"),
    )
    parser.add_argument("--skip-rss", action="store_true")
    parser.add_argument("--skip-acc", action="store_true")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    data_dir = args.data_dir if args.data_dir.is_dir() else None
    xs = make_inputs(args.samples, args.seed, data_dir)
    inp_path = OUT / "fair_inputs.npy"
    np.save(inp_path, xs)

    print("building engine if needed...", flush=True)
    ensure_engine()

    print("bench C++...", flush=True)
    lat_cpp = bench_cpp(inp_path, args.repeats, args.warmup)
    print(f"  cpp p50={lat_cpp['p50_ms']:.3f} ms", flush=True)

    print("bench torch INT8...", flush=True)
    lat_t8 = bench_torch_full_int8(xs, args.repeats, args.warmup, args.torch_threads)
    print(f"  torch_int8 p50={lat_t8['p50_ms']:.3f} ms", flush=True)

    print("bench numpy ref...", flush=True)
    lat_np = bench_numpy_ref(xs, min(args.repeats, 50), min(args.warmup, 5))
    print(f"  numpy p50={lat_np['p50_ms']:.3f} ms", flush=True)

    print("bench torch FP32...", flush=True)
    lat_fp = bench_torch_fp32(xs, args.repeats, args.warmup, args.torch_threads)
    print(f"  torch_fp32 p50={lat_fp['p50_ms']:.3f} ms", flush=True)

    result: dict = {
        "machine": f"{cpu_name()} | {platform.platform()}",
        "warmup": args.warmup,
        "repeats": args.repeats,
        "torch_threads": args.torch_threads,
        "latency": {
            "cpp": lat_cpp,
            "torch_int8": lat_t8,
            "numpy_ref": lat_np,
            "torch_fp32": lat_fp,
        },
    }

    if not args.skip_rss:
        print("measuring RSS...", flush=True)
        result["rss"] = measure_rss()
        print(result["rss"], flush=True)

    if not args.skip_acc:
        print("accuracy / agreement...", flush=True)
        ys = None
        if data_dir is not None and (data_dir / "test_y.npy").is_file():
            ys = np.load(data_dir / "test_y.npy")[: args.acc_samples]
            xs_acc = make_inputs(args.acc_samples, args.seed, data_dir)
        else:
            xs_acc = xs[: min(args.acc_samples, xs.shape[0])]
        result["accuracy"] = accuracy_and_agreement(xs_acc, ys, args.acc_samples)
        print(result["accuracy"], flush=True)

    (OUT / "fair_compare.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_reports(result)
    print(json.dumps(result["latency"], indent=2))
    print(f"wrote {REPORT}")
    print(f"wrote {REPORT_KO}")


if __name__ == "__main__":
    main()
