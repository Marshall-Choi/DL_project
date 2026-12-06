#!/usr/bin/env python3
"""Compare C++ engine logits (and int8 layer tensors) with the NumPy integer reference.

Packages:
  artifacts/int8_package           QAT weight-only backbone, legacy per-tensor act scales
  artifacts/int8_package_full_p999 FP32 backbone + per-channel p99.9 act scales (98.72% setting)
                                   build with scripts/export_full_int8_package.py

Which reference is used:
  weight_only                       quantize/int_ref.py::forward_weight_only
  full_int8, per-tensor act scales  quantize/int_ref.py::forward_full_int8
  full_int8, per-channel act scales scripts/int_ref_per_channel.py

No dataset needed: without --input a fixed random batch is generated. Bit-exactness
does not depend on the input distribution; accuracy does (see scripts/eval_cpp_accuracy.py).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from int_ref_per_channel import (  # noqa: E402
    PerChannelPackage,
    forward_full_int8_per_channel,
    has_per_channel_acts,
)
from quantize.export import load_package  # noqa: E402
from quantize.int_ref import AConvNetIntReference  # noqa: E402

EXE = ROOT / "engine/build/aconvnet_int8"


def build() -> None:
    subprocess.check_call(["bash", str(ROOT / "engine/build.sh")], cwd=ROOT)


def random_input(path: Path, n: int = 64, seed: int = 0) -> Path:
    if not path.is_file():
        rng = np.random.default_rng(seed)
        x = np.abs(rng.normal(0.0, 1.0, (n, 2, 88, 88))).astype(np.float32)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, x)
    return path


def torch_fake_quant_logits(pkg_dir: Path, x: np.ndarray) -> np.ndarray:
    """Muryeol Choi's PyTorch simulator (PTQAConvNet) for the same checkpoint + act scales."""
    import torch

    from models.aconvnet import AConvNet
    from quantize.ptq import apply_ptq, wrap_ptq

    manifest = json.loads((pkg_dir / "manifest.json").read_text(encoding="utf-8"))
    ckpt = torch.load(ROOT / manifest["checkpoint_source"], map_location="cpu", weights_only=False)
    model = AConvNet(num_classes=manifest["num_classes"], in_channels=manifest["in_channels"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    scales = torch.load(ROOT / manifest["act_scales_source"], map_location="cpu", weights_only=False)
    ptq = wrap_ptq(model, apply_ptq(model, scales, per_channel_weights=True), quantize_activations=True)
    ptq.eval()
    with torch.no_grad():
        return ptq(torch.from_numpy(x)).numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--int8-dir", type=Path, default=ROOT / "artifacts/int8_package")
    parser.add_argument("--input", type=Path, default=None, help="(N,2,88,88) float32 .npy")
    parser.add_argument("--mode", choices=("weight_only", "full_int8"), default="weight_only")
    parser.add_argument("--max-samples", type=int, default=32)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--layers", action="store_true", help="also compare int8 tensors per layer (full_int8)")
    parser.add_argument(
        "--torch-check",
        action="store_true",
        help="also compare with PyTorch fake-quant PTQAConvNet (per-channel package only)",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.rebuild or not EXE.is_file():
        build()
    per_channel = has_per_channel_acts(args.int8_dir)
    out = args.out or ROOT / "runs/rq2/verify" / f"{args.int8_dir.name}_{args.mode}"
    out.mkdir(parents=True, exist_ok=True)
    inp = args.input or random_input(ROOT / "runs/rq2/random_input.npy")

    x = np.load(inp).astype(np.float32)
    if args.max_samples > 0:
        x = x[: args.max_samples]
    tmp_in = out / "_batch_in.npy"
    np.save(tmp_in, x)
    cpp_path = out / "cpp_logits.npy"
    cmd = [str(EXE), "--package", str(args.int8_dir), "--input", str(tmp_in), "--output", str(cpp_path),
           "--mode", args.mode]
    dump_dir = out / "layers"
    if args.layers and args.mode == "full_int8":
        dump_dir.mkdir(exist_ok=True)
        cmd += ["--dump-dir", str(dump_dir)]
    subprocess.check_call(cmd, cwd=ROOT)

    ref_dump: dict[str, np.ndarray] = {}
    if args.mode == "weight_only":
        ref_name = "quantize/int_ref.py::forward_weight_only"
        ref_logits = AConvNetIntReference(load_package(args.int8_dir)).forward_weight_only(x)
    elif per_channel:
        ref_name = "scripts/int_ref_per_channel.py::forward_full_int8_per_channel"
        ref_logits = forward_full_int8_per_channel(PerChannelPackage(args.int8_dir), x, dump=ref_dump)
    else:
        ref_name = "quantize/int_ref.py::forward_full_int8"
        ref_logits = AConvNetIntReference(load_package(args.int8_dir)).forward_full_int8(x, dump=ref_dump)

    cpp_logits = np.atleast_2d(np.load(cpp_path))
    ref_logits = np.atleast_2d(ref_logits).astype(np.float32)
    diff = np.abs(ref_logits - cpp_logits)
    report: dict = {
        "package": str(args.int8_dir.relative_to(ROOT)) if args.int8_dir.is_relative_to(ROOT) else str(args.int8_dir),
        "mode": args.mode,
        "act_granularity": ("per_channel" if per_channel else "per_tensor") if args.mode == "full_int8" else "fp32",
        "reference": ref_name,
        "input": str(inp),
        "num_samples": int(x.shape[0]),
        "ref_vs_cpp_bit_exact_samples": int(np.sum(np.all(ref_logits == cpp_logits, axis=1))),
        "ref_vs_cpp_near_atol_1e-5_samples": int(np.sum(diff.max(axis=1) <= 1e-5)),
        "same_argmax_fraction": float(np.mean(ref_logits.argmax(1) == cpp_logits.argmax(1))),
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
    }

    if args.layers and args.mode == "full_int8":
        layers = {}
        for key, ref_t in ref_dump.items():
            if key == "logits":
                continue
            cpp_t = np.load(dump_dir / f"cpp_{key}.npy").reshape(ref_t.shape)
            mism = int(np.sum(cpp_t != ref_t))
            layers[key] = {"elements": int(ref_t.size), "mismatched": mism, "bit_exact": mism == 0}
        report["layers"] = layers

    if args.torch_check:
        if not (per_channel and args.mode == "full_int8"):
            raise SystemExit("--torch-check needs --mode full_int8 with a per-channel package")
        t_logits = torch_fake_quant_logits(args.int8_dir, x)
        td = np.abs(t_logits - cpp_logits)
        report["vs_torch_fake_quant"] = {
            "same_argmax_fraction": float(np.mean(t_logits.argmax(1) == cpp_logits.argmax(1))),
            "max_abs_diff": float(td.max()),
            "mean_abs_diff": float(td.mean()),
            "max_abs_logit": float(np.abs(t_logits).max()),
        }

    (out / "cpp_verify_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
