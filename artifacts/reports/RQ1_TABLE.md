# RQ1 — Quantization accuracy (Chen SOC, seed 12321)

Korean version: `RQ1_TABLE_ko.md`. Companion summary for talk/PPT: `docs/RQ1_SUMMARY.md`.

**Research question.** How much accuracy is lost when a compact CNN is quantized to INT8, and does QAT help compared with PTQ?

## Baseline (what we compare against)

| Item | Setting |
|------|---------|
| Model | Chen A-ConvNet (all-convolutional, 5 conv layers, no large FC) |
| Data | Official MSTAR SOC: train 17° (2747), test 15° (2425), 10 classes |
| Input | Mag + phase, center 88×88 (size cue removed) |
| Training | FP32, seed 12321, Chen-style protocol |
| **Baseline metric** | **FP32 test accuracy = 98.64%** |
| Checkpoint | `artifacts/checkpoints/fp32_chen_seed12321.pt` |

This baseline is the **accuracy reference** for RQ1. RQ2 deploys the INT8 package; RQ3 checks whether SOC accuracy itself is inflated by the split.

## Methodology (what we change vs baseline)

We keep the **same architecture, same SOC split, same test chips**. Only the **numeric representation and calibration** change.

| Method | Weights | Activations | How it differs from baseline |
|--------|---------|-------------|------------------------------|
| FP32 (baseline) | FP32 | FP32 | Reference |
| PTQ weight-only | INT8 (fake-quant) | FP32 | Post-training quantize weights; no retraining |
| QAT weight-only | INT8 (STE fake-quant) | FP32 | Fine-tune with fake-quant weights |
| PTQ full INT8 | INT8 | INT8 | Weights + activations quantized after calibration |
| Scale ablations | — | per-tensor **max** vs **per-channel p99.9** | Same PTQ path; only scale rule changes |

**Definitions we use (Jacob et al., CVPR 2018 style).**

- **PTQ:** calibrate scales on FP32 model, then evaluate with fake-quant / integer path — no (or minimal) retraining.
- **QAT:** insert fake-quant (straight-through estimator), fine-tune so weights adapt to quantization noise.
- **Symmetric INT8:** `q = clip(round(x / scale), -128, 127)` (`docs/ROUNDING.md`).
- **Weight scales:** per-channel (default) vs per-tensor.
- **Activation scales (full INT8):** calibrated on train batches; we compare **max-abs** vs **percentile 99.9**, and **per-tensor** vs **per-channel**.

Code: `quantize/` + `scripts/quantize_eval.py`, `scripts/train_qat.py`, `scripts/recover_full_int8.py`.

## Main results (official SOC test)

| Method | Weights | Activations | Test acc | Δ vs FP32 baseline |
|--------|---------|-------------|----------|--------------------|
| **FP32 baseline** | — | FP32 | **98.64%** | 0.00 pp |
| PTQ | per-channel | FP32 (weight-only) | 98.64% | 0.00 pp |
| PTQ | per-tensor | FP32 (weight-only) | 98.60% | −0.04 pp |
| QAT | per-channel | FP32 (weight-only fake-quant) | 98.72% | +0.08 pp |
| PTQ | per-channel | INT8 **per-tensor max-abs** | **47.75%** | **−50.89 pp** |
| PTQ | per-channel | INT8 **per-channel p99.9** | **98.72%** | +0.08 pp |

## Full-INT8 scale ablation (why the method matters)

Same FP32 checkpoint + PTQ full INT8; only activation scale rule changes (`artifacts/reports/full_int8_recovered_summary.json`).

| Activation scale rule | Test acc | Drop vs FP32 |
|-----------------------|----------|--------------|
| max, per-tensor | 75.71% | −22.9 pp |
| max, per-channel | 87.71% | −10.9 pp |
| p99.9, per-tensor | 96.54% | −2.1 pp |
| **p99.9, per-channel (chosen)** | **98.72%** | **+0.08 pp** |

## What improved vs baseline (honest claim)

| Claim | Evidence |
|-------|----------|
| **Not** “we beat Chen accuracy with a new net” | Architecture = Chen A-ConvNet; FP32 already ~98.6% |
| **Yes** — weight-only INT8 matches baseline | PTQ/QAT ≈ 98.60–98.72% |
| **Yes** — naive full INT8 fails; our calibration recovers it | max-abs → **47.75%**; **p99.9 per-channel → 98.72%** |
| **QAT vs PTQ** | Weight-only: QAT helps only **+0.08 pp**. Full INT8 success is driven by **scale design**, not by QAT |

**One-sentence takeaway for the talk.**  
*Against the FP32 SOC baseline (98.64%), INT8 does not hurt accuracy if scales are right; the methodological win is restoring full INT8 from a failed max-abs PTQ (47.75%) to 98.72% with per-channel p99.9 activation scales.*

## Artifacts

| Path | Role |
|------|------|
| `artifacts/checkpoints/fp32_chen_seed12321.pt` | FP32 baseline |
| `artifacts/checkpoints/qat_weight_only.pt` | QAT weight-only |
| `artifacts/int8_package_full_p999/` | Full INT8 package used by RQ2 (C++) |
| `artifacts/act_scales/full_int8_p999_ch.pt` | Chosen activation scales |
| `docs/ROUNDING.md` | Shared integer arithmetic contract |

## Limits

- Official table uses **seed 12321** (Chen-repro). Multi-seed mean/std not required for the main claim.
- Full INT8 numbers above are **PTQ** with calibrated scales; optional full-INT8 QAT is not the reported winner.
- Fake-quant PyTorch simulators can differ slightly from the NumPy/C++ integer path; RQ2 verifies bit-exact deployment of the chosen package.
