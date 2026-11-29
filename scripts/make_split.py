#!/usr/bin/env python3
"""RQ3: pool SOC train+test chips and re-split them at chip level (random / block).

Why chip level: build_patch_index.py turns every train chip into 49 overlapping
94x94 patches. If you split *patches*, near-identical crops of the same chip
land in both train and test (leak). So we re-split *chips* here, and only then
run build_patch_index.py on the output folder.

Output folder has exactly the same files/format as processed/aconvnet_128
(train_x.npy, train_y.npy, test_x.npy, test_y.npy, config.json, manifest.csv),
so build_patch_index.py and train_baseline.py work unchanged.

Modes
  random : per class, seeded shuffle; first n_test chips -> test (stratified).
  block  : per class, order chips by --block-key, cut into 2*K contiguous
           segments and alternate test/train/test/train...  (no randomness).
           --block-key index   : file-number order (proposal's "contiguous index")
           --block-key azimuth : target azimuth order (holds out angle sectors)

Per-class test counts default to the official SOC counts (15 deg set), so the
only thing that changes vs. SOC is *which* chips are in test.

Examples
  python scripts/make_split.py --mode random
  python scripts/make_split.py --mode block
  python scripts/make_split.py --mode block --block-key azimuth \
      --out-dir processed/block_az_split
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEP_RE = re.compile(r"(\d+)_DEG")


def load_manifest(src: Path, n_train: int, n_test: int, y_train, y_test) -> list[dict]:
    """Rows in pooled order: all train rows (array order), then all test rows."""
    with (src / "manifest.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    tr = [r for r in rows if r["split"] == "train"]
    te = [r for r in rows if r["split"] == "test"]
    if len(tr) != n_train or len(te) != n_test:
        raise SystemExit(
            f"manifest rows (train {len(tr)}, test {len(te)}) != arrays "
            f"(train {n_train}, test {n_test}); manifest must match the .npy files"
        )
    pooled = []
    for split, rs, ys in (("train", tr, y_train), ("test", te, y_test)):
        for i, (r, y) in enumerate(zip(rs, ys)):
            if int(r["label"]) != int(y):
                raise SystemExit(f"label mismatch at {split}[{i}]: manifest {r['label']} vs npy {y}")
            m = DEP_RE.search(r["path"])
            pooled.append(
                {
                    "src_split": split,
                    "src_index": i,
                    "class": r["class"],
                    "label": int(r["label"]),
                    "path": r["path"],
                    "file": Path(r["path"]).name,
                    "target_az": float(r["target_az"]),
                    "depression": int(m.group(1)) if m else -1,
                }
            )
    return pooled


def per_class_test_counts(by_class, test_ratio):
    out = {}
    for c, idxs in by_class.items():
        n = len(idxs)
        if test_ratio is None:
            out[c] = sum(1 for r in idxs if r["src_split"] == "test")
        else:
            out[c] = int(round(test_ratio * n))
        if not 0 < out[c] < n:
            raise SystemExit(f"class {c}: bad test count {out[c]} of {n}")
    return out


def assign_random(by_class, n_test, seed):
    rng = np.random.default_rng(seed)
    test = set()
    for c in sorted(by_class):  # fixed class order -> reproducible RNG stream
        rows = by_class[c]
        perm = rng.permutation(len(rows))
        test.update(id(rows[i]) for i in perm[: n_test[c]])
    return test


def assign_block(by_class, n_test, num_blocks, key):
    test = set()
    for c in sorted(by_class):
        rows = by_class[c]
        if key == "index":
            order = sorted(rows, key=lambda r: r["file"])
        else:
            order = sorted(rows, key=lambda r: (r["target_az"], r["file"]))
        n_te = n_test[c]
        n_tr = len(rows) - n_te
        te_sizes = [len(a) for a in np.array_split(np.arange(n_te), num_blocks)]
        tr_sizes = [len(a) for a in np.array_split(np.arange(n_tr), num_blocks)]
        pos = 0
        for s_te, s_tr in zip(te_sizes, tr_sizes):
            test.update(id(r) for r in order[pos : pos + s_te])
            pos += s_te + s_tr
    return test


def azimuth_leak_stats(by_class, is_test) -> dict:
    """For every test chip: angular distance to the closest same-class train chip."""
    any_dep, same_dep = [], []
    for rows in by_class.values():
        tr = [r for r in rows if not is_test(r)]
        az = np.array([r["target_az"] for r in tr])
        dep = np.array([r["depression"] for r in tr])
        for r in rows:
            if not is_test(r):
                continue
            d = np.abs((az - r["target_az"] + 180.0) % 360.0 - 180.0)
            any_dep.append(float(d.min()))
            m = dep == r["depression"]
            if m.any():
                same_dep.append(float(d[m].min()))
    a = np.array(any_dep)
    s = np.array(same_dep) if same_dep else np.array([np.nan])
    return {
        "nearest_train_az_deg_median": float(np.median(a)),
        "nearest_train_az_deg_p90": float(np.percentile(a, 90)),
        "frac_test_within_1deg": float((a <= 1.0 + 1e-6).mean()),
        "test_with_same_depression_train": len(same_dep),
        "nearest_same_depression_az_deg_median": float(np.nanmedian(s)) if same_dep else None,
    }


def write_split(out, pooled, test_ids, x_tr_src, x_te_src):
    srcs = {"train": x_tr_src, "test": x_te_src}
    meta_rows = []
    for split in ("train", "test"):
        rows = [r for r in pooled if (id(r) in test_ids) == (split == "test")]
        rows.sort(key=lambda r: (r["label"], r["file"]))  # same ordering style as preprocess
        shape = (len(rows),) + x_tr_src.shape[1:]
        xo = np.lib.format.open_memmap(out / f"{split}_x.npy", mode="w+", dtype=np.float32, shape=shape)
        for i, r in enumerate(rows):
            xo[i] = srcs[r["src_split"]][r["src_index"]]
        xo.flush()
        del xo
        np.save(out / f"{split}_y.npy", np.array([r["label"] for r in rows], dtype=np.int64))
        for r in rows:
            meta_rows.append({"split": split, **{k: r[k] for k in (
                "class", "label", "path", "target_az", "src_split", "src_index", "depression")}})
    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(meta_rows[0].keys()))
        w.writeheader()
        w.writerows(meta_rows)
    return meta_rows


def rel(p: Path) -> str:
    """Repo-relative path, so config.json does not record machine-specific paths."""
    try:
        return str(p.relative_to(ROOT.resolve()))
    except ValueError:
        return str(p)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src-dir", type=Path, default=ROOT / "processed" / "aconvnet_128")
    p.add_argument("--mode", choices=("random", "block"), required=True)
    p.add_argument("--out-dir", type=Path, default=None, help="default: processed/<mode>_split")
    p.add_argument("--seed", type=int, default=12321, help="random mode only")
    p.add_argument("--num-blocks", type=int, default=5, help="block mode: test blocks per class")
    p.add_argument("--block-key", choices=("index", "azimuth"), default="index")
    p.add_argument("--test-ratio", type=float, default=None,
                   help="per-class test fraction (default: keep official SOC per-class test counts)")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    src = args.src_dir.resolve()
    out = (args.out_dir or ROOT / "processed" / f"{args.mode}_split").resolve()
    if out == src:
        raise SystemExit("--out-dir must differ from --src-dir")
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        raise SystemExit(f"{out} is not empty (use --overwrite)")
    out.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    if cfg.get("format") != "aconvnet_mag_phase":
        raise SystemExit(f"expected chip-level aconvnet_mag_phase source, got {cfg.get('format')!r}")
    x_tr = np.load(src / "train_x.npy", mmap_mode="r")
    x_te = np.load(src / "test_x.npy", mmap_mode="r")
    y_tr = np.load(src / "train_y.npy")
    y_te = np.load(src / "test_y.npy")
    pooled = load_manifest(src, len(y_tr), len(y_te), y_tr, y_te)

    by_class: dict[str, list] = defaultdict(list)
    for r in pooled:
        by_class[r["class"]].append(r)
    n_test = per_class_test_counts(by_class, args.test_ratio)

    if args.mode == "random":
        test_ids = assign_random(by_class, n_test, args.seed)
    else:
        if args.num_blocks < 1:
            raise SystemExit("--num-blocks must be >= 1")
        test_ids = assign_block(by_class, n_test, args.num_blocks, args.block_key)

    meta = write_split(out, pooled, test_ids, x_tr, x_te)

    # ---- stats -------------------------------------------------------------
    soc_leak = azimuth_leak_stats(by_class, lambda r: r["src_split"] == "test")
    new_leak = azimuth_leak_stats(by_class, lambda r: id(r) in test_ids)
    mix = Counter((m["split"], m["depression"]) for m in meta)
    counts = {s: Counter(m["class"] for m in meta if m["split"] == s) for s in ("train", "test")}

    split_info = {
        "mode": args.mode,
        "source_dir": rel(src),
        "seed": args.seed if args.mode == "random" else None,
        "num_blocks": args.num_blocks if args.mode == "block" else None,
        "block_key": args.block_key if args.mode == "block" else None,
        "test_counts": "soc_per_class" if args.test_ratio is None else f"ratio={args.test_ratio}",
        "level": "chip (split before patching)",
        "depression_mix": {f"{s}_{d}deg": n for (s, d), n in sorted(mix.items())},
        "azimuth_leak": new_leak,
        "azimuth_leak_official_soc": soc_leak,
    }
    new_cfg = dict(cfg)
    new_cfg.update(
        {
            "train_count": int(sum(counts["train"].values())),
            "test_count": int(sum(counts["test"].values())),
            "split": split_info,
        }
    )
    (out / "config.json").write_text(json.dumps(new_cfg, indent=2), encoding="utf-8")

    # ---- sanity checks -----------------------------------------------------
    keys = [(m["src_split"], m["src_index"]) for m in meta]
    assert len(keys) == len(set(keys)) == len(pooled), "chip lost or duplicated"
    tr_keys = {(m["src_split"], m["src_index"]) for m in meta if m["split"] == "train"}
    te_keys = {(m["src_split"], m["src_index"]) for m in meta if m["split"] == "test"}
    assert not (tr_keys & te_keys), "chip in both train and test"

    names = cfg["class_names"]
    print(f"[{args.mode}] -> {rel(out)}")
    print(f"train {new_cfg['train_count']}  test {new_cfg['test_count']}")
    for s in ("train", "test"):
        print(f"  {s:5s}", {c: counts[s].get(c, 0) for c in names})
    print("  depression mix:", split_info["depression_mix"])
    print("  nearest same-class train azimuth for each test chip (deg):")
    for label, st in (("official SOC", soc_leak), (f"this split", new_leak)):
        print(
            f"    {label:12s} median {st['nearest_train_az_deg_median']:.1f}  "
            f"p90 {st['nearest_train_az_deg_p90']:.1f}  within1deg {st['frac_test_within_1deg']*100:.0f}%  "
            f"same-dep median {st['nearest_same_depression_az_deg_median']}"
        )


if __name__ == "__main__":
    main()
