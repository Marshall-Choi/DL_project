# RQ1 Summary — Presentation pack (Muryeol / team share)

Numbers & tables: `artifacts/reports/RQ1_TABLE.md` (EN) · `RQ1_TABLE_ko.md` (KO).  
Course focus: **clear baseline**, **clear methodology**, **what improved**, and **why something failed**.

---

## 0. Logic (after three internal reviews)

### Review 1 — Is the claim valid?
- **Invalid claim:** “We improved accuracy a lot over prior work.”  
  Chen-style FP32 already reaches ~98.6% on SOC.
- **Valid claim:** Against **our FP32 baseline (98.64%)**, we show INT8 can **match** that accuracy, while a **naive full-INT8 PTQ collapses to 47.75%**. The methodological fix is **per-channel p99.9 activation scales** → **98.72%**.

### Review 2 — Does this score well (clarity / depth)?
- Professors asked for **baseline vs improvement** and **named methods**.  
  We name: Chen A-ConvNet FP32 baseline · PTQ · QAT (STE) · weight-only vs full INT8 · max vs p99.9 · per-tensor vs per-channel.
- Showing the **47.75% failure** demonstrates understanding of *why* approaches fail (course goal).

### Review 3 — Final narrative for slides
1. Baseline = FP32 Chen on official SOC (**98.64%**).  
2. Method = INT8 PTQ/QAT + scale ablations (not a new backbone).  
3. Result = weight-only ≈ baseline; full INT8 only works with **p99.9 per-channel**.  
4. Answer to “Does QAT help?” = **slightly for weight-only (+0.08 pp)**; for full INT8, **calibration ≫ QAT**.

---

## 1. Baseline vs what we did (one slide)

| | Baseline | Our RQ1 work |
|--|----------|----------------|
| Model | Chen A-ConvNet | **Same** |
| Split | Official SOC 17°→15° | **Same** |
| Representation | FP32 | INT8 weights (± activations) |
| Extra knobs | — | PTQ / QAT, scale rules |
| Metric | 98.64% test acc | Keep ≈98.6–98.72% under INT8 |

**Improvement (precise wording).**  
We do **not** claim a new SOTA architecture. We improve **deployability**: full integer inference that **preserves** baseline accuracy, by replacing a failing scale rule with a working one.

---

## 2. Methodology (one slide)

```
FP32 Chen checkpoint (98.64%)
        │
        ├─► PTQ weight-only  ──► ~98.64%
        ├─► QAT weight-only  ──► 98.72%
        └─► PTQ full INT8
                 ├─ max-abs / per-tensor     ──► 47.75%  ✗
                 └─ p99.9 / per-channel      ──► 98.72%  ✓  → hand off to RQ2
```

Rounding contract: `docs/ROUNDING.md` (shared with C++).

---

## 3. Results to put on PPT (copy-paste)

**Table 1 — Main**

| Method | Test acc | Δ vs FP32 |
|--------|----------|-----------|
| FP32 baseline | 98.64% | — |
| PTQ weight-only (per-ch) | 98.64% | 0.00 |
| QAT weight-only | 98.72% | +0.08 |
| PTQ full INT8, max | **47.75%** | −50.89 |
| PTQ full INT8, p99.9 per-ch | **98.72%** | +0.08 |

**Table 2 — Scale ablation (optional, strong for “methodology”)**

| Scale | Acc |
|-------|-----|
| max tensor | 75.7% |
| max channel | 87.7% |
| p99.9 tensor | 96.5% |
| **p99.9 channel** | **98.72%** |

---

## 4. Five-minute talk script (English, ~1:40 for RQ1 segment)

Use if Muryeol speaks RQ1 only inside the team 5-minute slot (~90–100 seconds).

> Our **baseline** is a Chen-style A-ConvNet trained in FP32 on the official MSTAR SOC split—seventeen degrees for training and fifteen for test. That baseline reaches **98.64%** top-1 accuracy.  
> For **RQ1**, we do not change the architecture or the split. We ask how much accuracy we lose under **INT8** quantization, comparing **PTQ** and **QAT**.  
> If we quantize **weights only**, both PTQ and QAT stay essentially at the baseline—about **98.6 to 98.7%**. So weight compression is easy.  
> The hard case is **full INT8**, weights and activations. A naive **max-abs per-tensor** calibration collapses to **47.75%**. That shows INT8 is not automatically safe.  
> When we switch to **per-channel activation scales at the 99.9th percentile**, full INT8 recovers to **98.72%**—matching or slightly above the FP32 baseline.  
> So the methodological takeaway: **QAT helps only slightly for weight-only; the real fix for full INT8 is scale design.** That INT8 package is what RQ2 runs in C++.

**Korean cue (same content, for rehearsal).**  
베이스라인 FP32 98.64% → weight-only는 유지 → full INT8 max는 47%로 실패 → p99.9 채널별 스케일로 98.72% 회복 → QAT보다 스케일이 핵심.

---

## 5. Fifteen-minute video — RQ1 block (~5 minutes)

| Time | Slide | Say |
|------|-------|-----|
| 0:00–0:40 | Title + RQ1 question | State RQ1; point to team role (quantization) |
| 0:40–1:20 | Baseline table | Chen A-ConvNet, SOC, **98.64%** — “this is the baseline” |
| 1:20–2:20 | Methods diagram | PTQ vs QAT, weight-only vs full, STE / calibration |
| 2:20–3:40 | Main results table | Emphasize **47.75% vs 98.72%** |
| 3:40–4:30 | Scale ablation | Why p99.9 per-channel |
| 4:30–5:00 | Bridge to RQ2 | “This package is exported for the C++ engine” |

---

## 6. Q&A ammo

| Question | Short answer |
|----------|----------------|
| Did you beat the paper’s CNN? | We reproduce Chen-style FP32 (~98.6%), then keep it under INT8. |
| Why is INT8 sometimes higher than FP32? | +0.08 pp is within noise / mild regularization from fake-quant; treat as **parity**, not a new SOTA. |
| Why not only QAT? | Full INT8 failure was calibration; PTQ + p99.9 already recovers 98.72%. |
| Link to RQ3? | All RQ1 numbers are on **official SOC**, which RQ3 shows is harder than random/azimuth-leaky splits. |

---

## 7. Files to share with teammates

| File | Audience |
|------|----------|
| `artifacts/reports/RQ1_TABLE.md` | English slides / final report |
| `artifacts/reports/RQ1_TABLE_ko.md` | Team discussion (Korean) |
| `docs/RQ1_SUMMARY.md` | This pack: script + PPT cues |

Do **not** overwrite RQ1 headline numbers (98.64 / 98.72 / 47.75) in other experiments.
