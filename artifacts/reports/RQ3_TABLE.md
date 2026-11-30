# RQ3 — Does the train/test split inflate accuracy? (FP32 A-ConvNet, from scratch)

Same model, hyperparameters and patch pipeline as the SOC baseline (`train_baseline.py` defaults = `--chen-repro` values, `build_patch_index.py`, 88×88 input). Only the chip-level train/test assignment changes (`scripts/make_split.py`); per-class test counts equal SOC. Device: Apple MPS.

| Split | Seed | Best test acc (epoch) | Last epoch | Mean last 10 | Nearest train azimuth, median / p90 | Test chips 15° / 17° |
|---|---|---|---|---|---|---|
| Official SOC 17°→15° (RQ1, other machine) | 12321 | 98.64% | – | – | 0° / 1° (different depression) | 2425 / 0 |
| Official SOC 17°→15°, re-trained here | 12321 | 98.60% (51) | 97.94% | 98.08% ± 0.15 | 0° / 1° | 2425 / 0 |
| Random (per-class shuffle, seed 12321) | 12321 | 99.30% (83) | 99.05% | 99.12% ± 0.10 | 1° / 1° | 1142 / 1283 |
| Block, file-index order (5 blocks/class) | 12321 | 99.30% (57) | 99.09% | 99.10% ± 0.03 | 1° / 1° | 1237 / 1188 |
| Block, azimuth order (5 sectors/class) | 12321 | 89.57% (91) | 89.40% | 89.19% ± 0.17 | 9° / 15° | 1161 / 1264 |

*Nearest train azimuth*: for each test chip, angular distance to the closest same-class training chip (computed by `make_split.py`). *Best* picks the epoch by test accuracy (optimistic, same rule as RQ1); *last epoch* / *mean last 10* do not use the test set for selection.

## Per-class recall (best checkpoint)

| Split | 2S1 | BMP2 | BRDM2 | BTR60 | BTR70 | D7 | T62 | T72 | ZIL131 | ZSU234 |
|---|---|---|---|---|---|---|---|---|---|---|
| soc (seed 12321) | 97.4 | 94.9 | 98.2 | 97.4 | 100.0 | 99.3 | 99.6 | 99.0 | 100.0 | 99.3 |
| random_split (seed 12321) | 99.3 | 97.9 | 99.6 | 98.5 | 100.0 | 100.0 | 98.5 | 99.0 | 100.0 | 99.6 |
| block_split (seed 12321) | 98.2 | 99.5 | 99.3 | 99.0 | 100.0 | 100.0 | 99.6 | 98.0 | 99.6 | 99.6 |
| block_az_split (seed 12321) | 76.6 | 88.2 | 95.3 | 93.8 | 89.3 | 88.3 | 91.2 | 89.8 | 93.8 | 90.1 |
