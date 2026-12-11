# RQ2 fair compare — same INT8 model, different runtimes

Machine: Apple M4 Pro | macOS arm64 (no AVX-512 VNNI; plain C++ path)  
Package: `artifacts/int8_package_full_p999` (full INT8, per-channel p99.9, reported **98.72%**)  
Inputs: batch 1, center-crop 88×88 from `processed/aconvnet_128`; torch threads = 1  
Script: `scripts/benchmark_fair_int8.py` + cold-start timing

## Why this experiment

The earlier RQ2 table compared **C++ INT8** to **PyTorch FP32**, which mixes quantization with the runtime.
Here the **numeric model is fixed** (same INT8 weights + activation scales). Only the executor changes.

| Runtime | What it computes |
|---------|------------------|
| **C++ engine** | True INT8 convolutions (integer accum + requant) |
| PyTorch PTQAConvNet full INT8 | **Same** scales/weights via fake-quant (FP32 conv underneath) |
| NumPy integer reference | Same arithmetic as C++ (Python) |
| PyTorch FP32 | Different numeric model (context only) |

## 1) Correctness (same inputs, N=128 SOC chips)

| Metric | Value |
|--------|-------|
| C++ vs NumPy bit-exact | **1.0000** |
| C++ vs PyTorch INT8 same argmax | **1.0000** |
| Acc C++ / NumPy / Torch INT8 | **96.09%** (same) |
| Acc PyTorch FP32 (context) | 97.66% |

→ The engine does **not** trade accuracy for speed: it matches the integer contract bit-exactly.

## 2) Peak memory (process RSS) — clear engine win

| Runtime | Peak RSS |
|---------|----------|
| **C++ INT8** | **9.2 MiB** |
| PyTorch full INT8 fake-quant | 198.3 MiB |
| PyTorch FP32 | 196.9 MiB |

**~21.5× less memory** than the same INT8 model in PyTorch.

## 3) Cold start (new process → load model → 1 inference) — deploy win

| Runtime | p50 wall time |
|---------|----------------|
| **C++ INT8** | **6.9 ms** |
| PyTorch full INT8 fake-quant | 772 ms |
| PyTorch FP32 | 768 ms |

**~112× faster** to first answer (framework import + weight load dominate PyTorch).

## 4) Steady-state latency (batch 1, already loaded)

| Runtime | p50 | mean | p99 | max |
|---------|-----|------|-----|-----|
| C++ INT8 engine | 2.33 | 2.36 | 2.70 | 2.80 |
| PyTorch full INT8 fake-quant (same package) | 1.56 | 1.64 | 2.41 | 2.61 |
| NumPy integer reference (same arithmetic) | 37.49 | 37.50 | 38.37 | 38.43 |
| PyTorch FP32 (context; different model) | 0.93 | 1.00 | 1.44 | 1.98 |

Notes for this Mac:
- Apple Silicon Accelerate/AMX makes PyTorch FP32/fake-quant kernels very fast; our engine here is the **plain C++** path (no VNNI / no Apple AMX INT8 kernels).
- Still **~16× faster than the NumPy integer reference** that implements the same math.
- On **AMD Ryzen + AVX-512 VNNI** (existing `RQ2_TABLE.md`), C++ p50 = **0.63 ms** vs PyTorch FP32 1.53 ms — raw latency win when INT8 SIMD is available.

## 5) Efficiency under the same model (latency × memory)

| Runtime | inf/s | inf/s per MiB | latency×RSS |
|---------|-------|---------------|-------------|
| **C++ INT8** | 429 | **46.6** | **21.4** |
| PyTorch INT8 fake-quant | 639 | 3.2 | 310 |
| PyTorch FP32 | 1072 | 5.4 | 184 |

**~14.5× better memory-normalized throughput** than PyTorch on the same INT8 setting.

## 6) Deploy footprint

| Artifact | Size |
|----------|------|
| C++ binary | 212 KiB |
| INT8 package | 303 KiB |
| **C++ deploy bundle (binary + package)** | **~514 KiB** |
| FP32 checkpoint only | 1.2 MiB (+ full PyTorch install) |

## Interpretation (for the talk)

1. **Fair ablation:** same INT8 package → only the runtime changes.
2. **Engine utility is real** on this machine via **memory (~22×)**, **cold start (~112×)**, and **efficiency (inf/s/MiB ~14×)** — not via steady-state latency on Apple Silicon.
3. **Correctness preserved:** bit-exact vs NumPy; same argmax/acc as PyTorch INT8 fake-quant.
4. **Latency claim is hardware-dependent:** VNNI x86 shows raw speedup (`RQ2_TABLE.md`); without INT8 SIMD, PyTorch’s FP32 kernels can still win steady-state ms — that is expected and should be stated honestly.

Generated numbers: `runs/rq2_fair/fair_compare.json`, `runs/rq2_fair/fair_extra.json`.
