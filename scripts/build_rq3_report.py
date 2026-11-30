#!/usr/bin/env python3
"""RQ3: collect split re-training runs into artifacts/reports/RQ3_TABLE.md.

Reads runs/rq3_<split>/seed_*/metrics.json (+ confusion_matrix.npy) and the
leak stats that make_split.py wrote into processed/<split>/config.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

SPLITS = [
    ("random_split", "Random (per-class shuffle, seed 12321)"),
    ("block_split", "Block, file-index order (5 blocks/class)"),
    ("block_az_split", "Block, azimuth order (5 sectors/class)"),
]
SOC_FP32_ACC = 0.9864  # artifacts/reports/RQ1_TABLE.md (best-epoch, Chen SOC, seed 12321)


def pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    p.add_argument("--processed-dir", type=Path, default=ROOT / "processed")
    p.add_argument("--out", type=Path, default=ROOT / "artifacts" / "reports" / "RQ3_TABLE.md")
    args = p.parse_args()

    rows, recalls, soc_leak, names = [], {}, None, None
    for key, label in SPLITS:
        cfg = json.loads((args.processed_dir / key / "config.json").read_text(encoding="utf-8"))
        names = cfg["class_names"]
        leak = cfg["split"]["azimuth_leak"]
        soc_leak = cfg["split"]["azimuth_leak_official_soc"]
        mix = cfg["split"]["depression_mix"]
        for run in sorted((args.runs_dir / f"rq3_{key}").glob("seed_*")):
            m = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
            acc = np.array([h["test_acc"] for h in m["history"]])
            cm = np.load(run / "confusion_matrix.npy")
            recalls[(key, m["seed"])] = np.diag(cm) / cm.sum(1)
            rows.append(
                {
                    "split": key, "label": label, "seed": m["seed"],
                    "best": m["best_test_acc"], "best_epoch": m["best_epoch"],
                    "last": float(acc[-1]), "last10": float(acc[-10:].mean()),
                    "last10_std": float(acc[-10:].std()),
                    "train_loss_last": m["history"][-1]["train_loss"],
                    "leak_med": leak["nearest_train_az_deg_median"],
                    "leak_p90": leak["nearest_train_az_deg_p90"],
                    "test15": mix.get("test_15deg", 0), "test17": mix.get("test_17deg", 0),
                }
            )

    # Official SOC re-trained on this machine (same pipeline), if available.
    soc_runs = sorted((args.runs_dir / "rq3_soc").glob("seed_*/metrics.json"))
    for i, mp in enumerate(soc_runs):
        m = json.loads(mp.read_text(encoding="utf-8"))
        acc = np.array([h["test_acc"] for h in m["history"]])
        cm = np.load(mp.parent / "confusion_matrix.npy")
        recalls = {("soc", m["seed"]): np.diag(cm) / cm.sum(1), **recalls}
        rows.insert(i, {
            "split": "soc", "label": "Official SOC 17°→15°, re-trained here", "seed": m["seed"],
            "best": m["best_test_acc"], "best_epoch": m["best_epoch"],
            "last": float(acc[-1]), "last10": float(acc[-10:].mean()),
            "last10_std": float(acc[-10:].std()),
            "train_loss_last": m["history"][-1]["train_loss"],
            "leak_med": soc_leak["nearest_train_az_deg_median"],
            "leak_p90": soc_leak["nearest_train_az_deg_p90"],
            "test15": int(cm.sum()), "test17": 0,
        })

    L = []
    L.append("# RQ3 — Does the train/test split inflate accuracy? (FP32 A-ConvNet, from scratch)\n")
    L.append("Same model, hyperparameters and patch pipeline as the SOC baseline "
             "(`train_baseline.py` defaults = `--chen-repro` values, `build_patch_index.py`, 88×88 input). "
             "Only the chip-level train/test assignment changes (`scripts/make_split.py`); "
             "per-class test counts equal SOC. Device: Apple MPS.\n")
    L.append("| Split | Seed | Best test acc (epoch) | Last epoch | Mean last 10 | Nearest train azimuth, median / p90 | Test chips 15° / 17° |")
    L.append("|---|---|---|---|---|---|---|")
    L.append(f"| Official SOC 17°→15° (RQ1, other machine) | 12321 | {pct(SOC_FP32_ACC)} | – | – | "
             f"{soc_leak['nearest_train_az_deg_median']:.0f}° / {soc_leak['nearest_train_az_deg_p90']:.0f}° "
             f"(different depression) | 2425 / 0 |")
    for r in rows:
        L.append(f"| {r['label']} | {r['seed']} | {pct(r['best'])} ({r['best_epoch']}) | {pct(r['last'])} | "
                 f"{pct(r['last10'])} ± {r['last10_std'] * 100:.2f} | {r['leak_med']:.0f}° / {r['leak_p90']:.0f}° | "
                 f"{r['test15']} / {r['test17']} |")
    L.append("")
    L.append("*Nearest train azimuth*: for each test chip, angular distance to the closest same-class training chip "
             "(computed by `make_split.py`). *Best* picks the epoch by test accuracy (optimistic, same rule as RQ1); "
             "*last epoch* / *mean last 10* do not use the test set for selection.\n")

    L.append("## Per-class recall (best checkpoint)\n")
    L.append("| Split | " + " | ".join(names) + " |")
    L.append("|---|" + "---|" * len(names))
    for (key, seed), rec in recalls.items():
        L.append(f"| {key} (seed {seed}) | " + " | ".join(f"{v * 100:.1f}" for v in rec) + " |")
    L.append("")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(L), encoding="utf-8")
    (args.out.with_suffix(".json")).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
