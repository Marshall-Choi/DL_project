#!/usr/bin/env python3
"""Test-set accuracy of the C++ INT8 engine (needs the Chen SOC data; RQ2 optional step).

Loads only the test split, the same way scripts/recover_full_int8.py does
(build_loaders with per_channel_scale=False; the test transform is a fixed center crop),
so the small test-only archive from docs/SHARING.md (test_x.npy, test_y.npy,
config.json) is enough. Runs engine/build/aconvnet_int8 on all of it, and reports
accuracy next to the PyTorch fake-quant simulator. Expected: ~98.72% for
artifacts/int8_package_full_p999 (the same number as RQ1, since C++ is bit-exact with
the NumPy reference and agrees in argmax with the simulator).

    python scripts/eval_cpp_accuracy.py --data-dir processed/aconvnet_patches_chen
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from mstar.dataset import AConvNetDataset, AConvNetPatchDataset  # noqa: E402
from verify_cpp_engine import EXE, build, torch_fake_quant_logits  # noqa: E402


def load_test_set(data_dir: Path, seed: int) -> torch.utils.data.Dataset:
    """Test split only; mirrors train_baseline.build_loaders(per_channel_scale=False)."""
    cfg = data_dir / "config.json"
    fmt = json.loads(cfg.read_text(encoding="utf-8")).get("format", "") if cfg.exists() else ""
    if fmt == "aconvnet_patches":
        return AConvNetPatchDataset(data_dir, "test", seed=seed, scale=False)
    if fmt == "aconvnet_mag_phase":
        return AConvNetDataset(data_dir, "test", seed=seed, scale=False)
    raise SystemExit(f"unsupported data format {fmt!r} in {cfg} (need 2-channel A-ConvNet data)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "processed/aconvnet_patches_chen")
    parser.add_argument("--int8-dir", type=Path, default=ROOT / "artifacts/int8_package_full_p999")
    parser.add_argument("--mode", choices=("weight_only", "full_int8"), default="full_int8")
    parser.add_argument("--seed", type=int, default=12321)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/rq2/accuracy")
    parser.add_argument("--no-torch", action="store_true", help="skip the PyTorch simulator comparison")
    args = parser.parse_args()

    if not EXE.is_file():
        build()
    test_loader = torch.utils.data.DataLoader(load_test_set(args.data_dir, args.seed), batch_size=100, shuffle=False)
    xs, ys = [], []
    for images, labels in test_loader:
        xs.append(images.numpy().astype(np.float32))
        ys.append(labels.numpy())
    x = np.concatenate(xs)
    y = np.concatenate(ys)

    args.out.mkdir(parents=True, exist_ok=True)
    inp, outp = args.out / "test_x.npy", args.out / "cpp_logits.npy"
    np.save(inp, x)
    subprocess.check_call([str(EXE), "--package", str(args.int8_dir), "--input", str(inp), "--output", str(outp),
                           "--mode", args.mode], cwd=ROOT)
    pred = np.load(outp).argmax(1)
    report = {
        "package": str(args.int8_dir),
        "mode": args.mode,
        "num_test": int(len(y)),
        "cpp_test_acc": float(np.mean(pred == y)),
    }
    if not args.no_torch and args.mode == "full_int8" and (args.int8_dir / "act_scales").is_dir():
        t_pred = torch_fake_quant_logits(args.int8_dir, x).argmax(1)
        report["torch_fake_quant_test_acc"] = float(np.mean(t_pred == y))
        report["cpp_vs_torch_same_argmax"] = float(np.mean(t_pred == pred))
    inp.unlink()
    (args.out / "accuracy.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
