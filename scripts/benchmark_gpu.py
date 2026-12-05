#!/usr/bin/env python3
"""PyTorch FP32 batch-1 latency on a CUDA GPU (RQ2 comparison row; run on a GPU machine).

    python scripts/benchmark_gpu.py            # -> runs/rq2/benchmark_gpu.json

Send the JSON back; with it at runs/rq2/benchmark_gpu.json,
`python scripts/benchmark_rq2.py --report-only` adds a GPU row to RQ2_TABLE.md.
No dataset needed (random input). Uses the same model and timing rule as the CPU rows:
batch 1, warm-up then N timed calls, each call synchronized (time to result on the host).
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.aconvnet import AConvNet  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "artifacts/checkpoints/fp32_chen_seed12321.pt")
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=2000)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/rq2/benchmark_gpu.json")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not available on this machine")
    dev = torch.device("cuda")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = AConvNet(num_classes=len(ck.get("class_names") or []) or 10, in_channels=int(ck.get("in_channels", 2)))
    model.load_state_dict(ck["model_state"])
    model.eval().to(dev)

    rng = np.random.default_rng(0)
    xs = torch.from_numpy(np.abs(rng.normal(0, 1, (64, 2, 88, 88))).astype(np.float32)).to(dev)
    ms = []
    with torch.inference_mode():
        for k in range(args.warmup):
            model(xs[k % 64 : k % 64 + 1])
        torch.cuda.synchronize()
        for k in range(args.repeats):
            x = xs[k % 64 : k % 64 + 1]
            t0 = time.perf_counter()
            model(x)
            torch.cuda.synchronize()
            ms.append((time.perf_counter() - t0) * 1e3)
    a = np.array(ms)
    res = {
        "name": f"PyTorch FP32 GPU ({torch.cuda.get_device_name(0)}, other machine)",
        "engine": "pytorch-cuda",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "host": platform.platform(),
        "batch_size": 1,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "latency_ms_mean": float(a.mean()),
        "latency_ms_std": float(a.std()),
        "latency_ms_p50": float(np.percentile(a, 50)),
        "latency_ms_p95": float(np.percentile(a, 95)),
        "latency_ms_p99": float(np.percentile(a, 99)),
        "latency_ms_max": float(a.max()),
        "gpu_memory_allocated_peak_mib": torch.cuda.max_memory_allocated() / 2**20,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
