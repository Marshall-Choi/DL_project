# SAR ATR → INT8 → C++ engine

**UNIST CSE36501 Deep Learning (Fall 2026)**  
Chen-style A-ConvNet on **MSTAR SOC**, then **INT8 quantization (RQ1)** and a **hand-written INT8 C++ engine (RQ2)**, with **split-validity checks (RQ3)**.

**GitHub:** https://github.com/Marshall-Choi/DL_project

---

## For graders (start here)

| What to look at | Where |
|-----------------|--------|
| **Baseline** | Chen A-ConvNet **FP32**, official SOC (17°→15°), **98.64%** |
| **Claim** | Keep that accuracy under **full INT8**, then run it **without PyTorch** in C++, bit-exact |
| **Headline numbers** | INT8 / C++ **98.72%** · test **2425/2425 bit-exact** · **2.4×** faster · **19×** less RSS (VNNI CPU) |
| **Result tables** | [`artifacts/reports/RQ1_TABLE.md`](artifacts/reports/RQ1_TABLE.md) · [`RQ2_TABLE.md`](artifacts/reports/RQ2_TABLE.md) · [`RQ3_TABLE.md`](artifacts/reports/RQ3_TABLE.md) |
| **Story / logic** | [`docs/팀공유_논리흐름_양자화설명.md`](docs/팀공유_논리흐름_양자화설명.md) |
| **Reproduce C++ (no dataset)** | § [Quick check](#quick-check-no-mstar-download) below |

**What we are *not* claiming:** a new SOTA CNN. We reproduce Chen-level FP32, then show INT8 + deployable C++ while **holding accuracy**.

```text
FP32 baseline (trained) 98.64%
        │  frozen weights
        ▼
RQ1  PTQ full INT8 + per-channel p99.9 scales  →  98.72%
        │  same package
        ▼
RQ2  C++ INT8 engine (bit-exact, + AVX-512 VNNI)  →  same acc, faster / lighter
        │
RQ3  Resplit FP32 from scratch  →  SOC score is not an easy-split artifact
```

| Who | RQ | Role |
|-----|----|------|
| Muryeol Choi | RQ1 | Quantization (PTQ/QAT, scale ablation) |
| Sungwoo Lee | RQ2 | C++ INT8 engine, bit-exact, VNNI, benchmarks |
| Hyunseok Lim | RQ3 | Train/test split honesty (FP32 retrain only) |

---

## Baseline vs what we changed

| | **Baseline** | **Ours** |
|--|--------------|----------|
| Model | A-ConvNet (Chen et al., TGRS 2016) | **Same** |
| Split | Official SOC 17° train / 15° test | **Same** for RQ1–RQ2 |
| Precision | FP32 | INT8 weights + activations (full INT8) |
| Training | From scratch → `fp32_chen_seed12321.pt` | Main path: **frozen** + PTQ scales (QAT only as ablation) |
| Runtime | PyTorch | Hand-written **C++** (`engine/`) |
| Metric | **98.64%** | **98.72%** (treat as *on par*, not “better”) |

**Frozen vs trained:** only the FP32 baseline (and RQ3/QAT ablations) is trained. The deploy package and C++ engine do **inference only**.

---

## Results (official SOC, seed 12321)

### RQ1 — Quantization

| Method | Test acc | vs FP32 |
|--------|----------|---------|
| FP32 baseline | **98.64%** | — |
| PTQ weight-only | 98.64% | 0.00 |
| QAT weight-only | 98.72% | +0.08 |
| PTQ full INT8, **naive max** | **47.75%** | −50.89 |
| PTQ full INT8, **per-channel p99.9** (adopted) | **98.72%** | +0.08 |

→ Failure→fix is the methodological point: **scale design**, not a new backbone. Details: [`artifacts/reports/RQ1_TABLE.md`](artifacts/reports/RQ1_TABLE.md), [`docs/RQ1_SUMMARY.md`](docs/RQ1_SUMMARY.md).

### RQ2 — C++ engine (package `artifacts/int8_package_full_p999`)

| | C++ INT8 (1 core) | PyTorch FP32 (1 thread) |
|--|-------------------|-------------------------|
| Test acc (2425) | **98.72%** | 98.64% |
| Bit-exact vs NumPy ref | **2425/2425** | — |
| Latency p50 / worst | **0.63 / 1.97 ms** | 1.53 / 3.42 ms |
| Peak RSS | **13.7 MB** | 256 MB |
| Model size | **299 KB** | 1.2 MB |

Measured on AMD Ryzen 7 7840U (WSL2) with **AVX-512 VNNI**.  
Without VNNI (plain C++ / Colab Xeon): still bit-exact, but **slower than PyTorch** → speedup needs **INT8 SIMD instructions implemented in our kernels**, not “C++ magic.”  
Tables: [`RQ2_TABLE.md`](artifacts/reports/RQ2_TABLE.md) · summary: [`docs/RQ2_SUMMARY.md`](docs/RQ2_SUMMARY.md) · fair same-INT8 compare: [`RQ2_FAIR_COMPARE.md`](artifacts/reports/RQ2_FAIR_COMPARE.md).

### RQ3 — Is 98% inflated by the split?

Resplit **only**, retrain FP32 from scratch. SOC stays ~98%; easy splits can look higher; held-out azimuth drops (~89%).  
→ Main SOC numbers are not an easy-split cheat. [`artifacts/reports/RQ3_TABLE.md`](artifacts/reports/RQ3_TABLE.md).

---

## Quick check (no MSTAR download)

Needs: `g++`, Python 3, `numpy`, `torch` (for optional PyTorch checks).

```bash
git clone https://github.com/Marshall-Choi/DL_project.git
cd DL_project
pip install -r requirements.txt   # torch, numpy, …

# Build C++ engine
bash engine/build.sh

# Bit-exact check vs NumPy (random inputs; no dataset)
python scripts/verify_cpp_engine.py \
  --int8-dir artifacts/int8_package_full_p999 \
  --mode full_int8 --layers --max-samples 32

# Optional: latency / memory tables (writes under runs/, gitignored)
# python scripts/benchmark_rq2.py
```

Full SOC accuracy (2425 chips) needs `processed/aconvnet_128/test_{x,y}.npy` (not in git; see [`docs/SHARING.md`](docs/SHARING.md)):

```bash
python scripts/eval_cpp_accuracy.py \
  --int8-dir artifacts/int8_package_full_p999 \
  --data-dir processed/aconvnet_128
```

Rounding contract shared by NumPy ref and C++: [`docs/ROUNDING.md`](docs/ROUNDING.md).

---

## Repository layout

```text
README.md                 ← you are here (grader entry)
Proposal_Written.tex/.pdf
artifacts/                tracked: checkpoints, INT8 packages, result tables
  checkpoints/fp32_chen_seed12321.pt     FP32 baseline (98.64%)
  int8_package_full_p999/                ★ deploy package (98.72%)
  reports/RQ{1,2,3}_*.md                 result tables
docs/                     RQ summaries, ROUNDING, HANDOFF_CPP, TEAM_GUIDE
engine/                   C++ INT8 inference (+ vnni_kernels.hpp)
quantize/                 PTQ / QAT / NumPy int ref
scripts/                  train, calibrate, export, verify, benchmark
models/aconvnet.py        A-ConvNet
mstar/                    MSTAR I/O & SOC helpers
```

**Not in git (on purpose):** `data/`, `processed/`, `runs/`, `engine/build/` — see `.gitignore`. Rebuild the binary with `bash engine/build.sh`.

| Path | Role |
|------|------|
| `artifacts/int8_package_full_p999/` | **Main** full-INT8 package for RQ2 |
| `artifacts/int8_package/` | Legacy / weight-only comparisons (do **not** use as the 98.72% story) |
| `artifacts/act_scales/full_int8_p999_ch.pt` | Activation scales (calibrated on FP32) |

---

## Document map by RQ

| RQ | Read first | Code |
|----|------------|------|
| RQ1 | [`docs/RQ1_SUMMARY.md`](docs/RQ1_SUMMARY.md), [`RQ1_TABLE.md`](artifacts/reports/RQ1_TABLE.md) | `quantize/`, `scripts/quantize_eval.py`, `recover_full_int8.py` |
| RQ2 | [`docs/RQ2_SUMMARY.md`](docs/RQ2_SUMMARY.md), [`HANDOFF_CPP.md`](docs/HANDOFF_CPP.md) | `engine/`, `scripts/verify_cpp_engine.py`, `benchmark_rq2.py` |
| RQ3 | [`artifacts/reports/RQ3_TABLE.md`](artifacts/reports/RQ3_TABLE.md), [`TEAM_GUIDE.md`](docs/TEAM_GUIDE.md) | `scripts/make_split.py`, `train_baseline.py` |
| Full narrative | [`docs/팀공유_논리흐름_양자화설명.md`](docs/팀공유_논리흐름_양자화설명.md) | — |

---

## References

- Chen et al., *Target Classification Using the Deep Convolutional Networks for SAR Images*, IEEE TGRS 2016 (A-ConvNet / SOC protocol).
- Jacob et al., *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*, CVPR 2018 (QAT / STE).
- MSTAR Public Target Chips (AFRL SDMS).
