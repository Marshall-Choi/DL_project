# RQ2 — C++ INT8 엔진: 정확성과 효율

영어판: `RQ2_TABLE.md`. `scripts/benchmark_rq2.py`와 `scripts/verify_cpp_engine.py`로 생성.
측정 PC: AMD Ryzen 7 7840U w/ Radeon 780M Graphics, 논리 CPU 16개, Linux-6.6.87.2-microsoft-standard-WSL2-x86_64-with-glibc2.39.

## 공식 SOC test set (2425장)

| 패키지 | 모드 | C++ test 정확도 | NumPy 정답지와 logits 비트 일치 | PyTorch 시뮬레이터와 argmax 일치 |
|---|---|---|---|---|
| `artifacts/int8_package_full_p999` | full_int8 | **98.72%** (2394/2425) | 2425/2425 | 100% |

RQ1의 이 설정(PTQ full INT8, 채널별 p99.9) 결과 98.72%를 C++ 엔진이 그대로 재현함.
test 칩: `processed/aconvnet_128` (가운데 88x88 크롭), RQ1과 같은 test set.

## 정확성 (C++ vs NumPy 정수 정답지, 랜덤 입력)

| 패키지 | 모드 | 활성 스케일 | 입력 | 샘플 수 | logits 비트 일치 | 레이어별 int8 텐서 | argmax 일치 | 최대 차이 |
|---|---|---|---|---|---|---|---|---|
| `artifacts/int8_package_full_p999` | full_int8 | 채널별 | signed_input | 128 | 128/128 | 전부 일치 | 100% | 0 |
| `artifacts/int8_package_full_p999` | full_int8 | 채널별 | stress_input | 256 | 256/256 | 전부 일치 | 100% | 0 |
| `artifacts/int8_package` | full_int8 | 레이어당 1개 | signed_input | 128 | 128/128 | 전부 일치 | 100% | 0 |
| `artifacts/int8_package` | full_int8 | 레이어당 1개 | stress_input | 256 | 256/256 | 전부 일치 | 100% | 0 |
| `artifacts/int8_package` | weight_only | FP32 | stress_input | 256 | 0/256 | — | 100% | 7.6e-05 |

입력은 랜덤 (데이터 불필요):
- `stress_input`: |N(0,1)|, 절반은 3배로 키워 INT8 범위를 넘김, 일부는 전부 0
- `signed_input`: N(0, 1.5), 음수 포함. 죽은 채널(스케일이 거의 0)까지 잘리는 경우를 만듦

VNNI 빌드와 순수 C++ 빌드는 같은 결과를 냄.
weight_only는 FP32 활성이라 C++와 NumPy의 float 덧셈 순서가 달라 1e-5 수준의 차이가 남 (정상).
bit-exact는 산술 규칙이 고정된 full INT8 기준 (`docs/ROUNDING.md`).

## 지연 (batch 1)

| 엔진 | p50 (ms) | 평균 (ms) | p99 (ms) | 최악 (ms) |
|---|---|---|---|---|
| C++ INT8 full, 채널별 p99.9 활성 스케일 (98.72% 설정) | 0.63 | 0.65 | 1.03 | 1.97 |
| C++ INT8 full, 채널별 p99.9, VNNI 없이 (순수 C++) | 1.85 | 1.90 | 3.20 | 3.82 |
| C++ INT8 full, per-tensor 활성 스케일 (옛 스케일) | 0.61 | 0.62 | 1.01 | 2.10 |
| C++ INT8 가중치 + FP32 활성 (weight_only) | 2.02 | 2.11 | 3.71 | 6.12 |
| PyTorch FP32 CPU, 스레드 1개 | 1.53 | 1.60 | 3.00 | 3.42 |
| PyTorch FP32 CPU, 스레드 16개 | 1.12 | 1.65 | 9.44 | 77.87 |
| PyTorch FP32 GPU (Tesla T4, 다른 기계) | 0.48 | 0.51 | 0.90 | 1.49 |

워밍업 200회 뒤 2000회 측정.
C++는 단일 스레드, BLAS 없음, `-O3 -march=native` 빌드.
INT8 conv는 CPU가 지원하면 AVX-512 VNNI 명령어(`vpdpbusd`, `vpdpwssd`)를 씀.
"VNNI 없이" 행은 같은 엔진을 `-DACONV_NO_VNNI`로 빌드한 것 (순수 C++17, 컴파일러 자동 벡터화).
weight_only(FP32 활성)에는 VNNI 경로가 없음.
GPU: 다른 기계에서 측정 (Tesla T4), `runs/rq2/benchmark_gpu.json`.

### 두 번째 CPU: Intel(R) Xeon(R) CPU @ 2.00GHz (Google Colab), AVX-512 VNNI 없음 (순수 C++ 경로)

| 엔진 | p50 (ms) |
|---|---|
| C++ INT8 full, 채널별 p99.9 활성 스케일 (98.72% 설정) | 6.69 |
| C++ INT8 full, per-tensor 활성 스케일 (옛 스케일) | 5.58 |
| C++ INT8 가중치 + FP32 활성 (weight_only) | 5.09 |
| PyTorch FP32 CPU, 스레드 1개 | 3.07 |
| PyTorch FP32 CPU, 스레드 2개 | 3.02 |

이 CPU에서도 bit-exact: logits 32/32, 레이어 전부 일치 (98.72% 패키지).
VNNI가 없으면 C++가 PyTorch보다 약 2배 느림 → 위 "VNNI 없이" 행과 같은 결론.
원본: `artifacts/reports/rq2_raw/benchmark_colab_cpu.json`.

## 최대 메모리 (프로세스 전체)

| 프로세스 | 최대 RSS |
|---|---|
| C++ INT8 full, 채널별 p99.9 활성 스케일 (98.72% 설정) | 13.7 MiB |
| C++ INT8 가중치 + FP32 활성 (weight_only) | 13.7 MiB |
| PyTorch FP32 CPU (python + torch + 모델) | 256.2 MiB |
|   그중 python + torch import만 | 237.0 MiB |

## 모델 크기

| 항목 | 바이트 |
|---|---|
| 파라미터 수 | 303,898 |
| FP32 파라미터 | 1,215,592 (1.2 MiB) |
| INT8 가중치 | 303,648 |
| + FP32 가중치 스케일·bias | 2,000 |
| + 활성 스케일 | 968 |
| INT8 합계 | 306,616 (299 KiB), 3.96배 작음 |
| FP32 체크포인트 파일 (.pt) | 1,219,541 |
| INT8 패키지 파일 (.npy + manifest) | 309,763 |
| C++ 엔진 실행 파일 | 312,256 |
