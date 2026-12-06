#!/usr/bin/env python3
"""Build the INT8 package for the 98.72% full-INT8 setting (RQ2 engine input).

The per-channel p99.9 activation scales in artifacts/act_scales/full_int8_p999_ch.pt
were calibrated by scripts/recover_full_int8.py on the *FP32* checkpoint with
per-channel PTQ weights. So the matching weights come from fp32_chen_seed12321.pt,
not from the QAT weight-only backbone in artifacts/int8_package/.

Output layout (read by engine/ and scripts/verify_cpp_engine.py):
    <out>/manifest.json
    <out>/conv1..conv5/{weight_q,scale_w,bias_fp}.npy
    <out>/act_scales/{in,conv1,conv2,conv3,conv4}.npy   float32, one value per channel

No data needed. Uses quantize/ read-only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.aconvnet import AConvNet  # noqa: E402
from quantize.export import build_int8_layers  # noqa: E402

ACT_NAMES = ("in", "conv1", "conv2", "conv3", "conv4")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--checkpoint", type=Path, default=ROOT / "artifacts/checkpoints/fp32_chen_seed12321.pt"
    )
    parser.add_argument(
        "--act-scales", type=Path, default=ROOT / "artifacts/act_scales/full_int8_p999_ch.pt"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/int8_package_full_p999")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    in_ch = int(ckpt.get("in_channels", 2))
    nclass = len(ckpt.get("class_names") or []) or 10
    model = AConvNet(num_classes=nclass, in_channels=in_ch)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    layers = build_int8_layers(model, per_channel=True)
    scales = torch.load(args.act_scales, map_location="cpu", weights_only=False)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    for name, p in layers.items():
        d = out / name
        d.mkdir(exist_ok=True)
        np.save(d / "weight_q.npy", p.weight_q.astype(np.int8))
        np.save(d / "scale_w.npy", np.asarray(p.scale_w, dtype=np.float32).reshape(-1))
        np.save(d / "bias_fp.npy", np.asarray(p.bias_fp, dtype=np.float32).reshape(-1))

    act_dir = out / "act_scales"
    act_dir.mkdir(exist_ok=True)
    for name in ACT_NAMES:
        s = scales[name].detach().cpu().numpy().astype(np.float32).reshape(-1)
        if not np.all(s > 0):
            raise ValueError(f"non-positive activation scale in {name}")
        np.save(act_dir / f"{name}.npy", s)

    manifest = {
        "weight_granularity": "per_channel",
        "act_granularity": "per_channel",
        "act_scales_dir": "act_scales",
        "act_method": "p999",
        "quantize_activations": True,
        "deploy_path": "full_int8",
        "checkpoint_source": str(args.checkpoint.relative_to(ROOT)),
        "act_scales_source": str(args.act_scales.relative_to(ROOT)),
        "reported_test_acc": 0.9872164948453608,
        "num_classes": nclass,
        "in_channels": in_ch,
        "rounding": "numpy.round (half to even), clip [-128,127]",
        "conv_rule": "y[oc] = sum_c float(acc_c) * float32(s_in[c]*s_w[oc]) (c ascending, float32) + bias[oc]",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
