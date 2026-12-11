# RQ2 공정 비교 — 같은 INT8 모델, 실행기만 다름

측정: Apple M4 Pro | macOS arm64 (AVX-512 VNNI 없음 → plain C++ 경로)  
패키지: `artifacts/int8_package_full_p999` (full INT8, 채널별 p99.9, 보고 **98.72%**)  
입력: batch 1, `processed/aconvnet_128` 중앙 88×88 crop; torch threads = 1  
스크립트: `scripts/benchmark_fair_int8.py` + 콜드스타트 측정

## 왜 이 실험인가

기존 RQ2 표는 **C++ INT8 vs PyTorch FP32**라서 양자화와 런타임이 섞인다.
여기서는 **숫자 모델(가중치·활성 스케일)을 고정**하고 실행기만 바꾼다.

| 실행기 | 하는 일 |
|--------|---------|
| **C++ 엔진** | 진짜 INT8 합성곱 |
| PyTorch full INT8 fake-quant | **같은** 패키지를 fake-quant로 (내부는 FP32 conv) |
| NumPy 정수 정답지 | C++와 같은 산술 (파이썬) |
| PyTorch FP32 | 다른 모델 (참고) |

## 1) 정확성 (동일 입력, SOC 128장)

| 지표 | 값 |
|------|-----|
| C++ vs NumPy bit-exact | **1.0000** |
| C++ vs PyTorch INT8 argmax 일치 | **1.0000** |
| Acc C++ / NumPy / Torch INT8 | **96.09%** (동일) |
| Acc PyTorch FP32 (참고) | 97.66% |

→ 엔진이 답을 바꿔 속도를 내는 것이 아님. 정수 계약을 bit-exact로 지킨다.

## 2) 메모리 (프로세스 peak RSS) — 확실한 엔진 이득

| 실행기 | Peak RSS |
|--------|----------|
| **C++ INT8** | **9.2 MiB** |
| PyTorch full INT8 fake-quant | 198.3 MiB |
| PyTorch FP32 | 196.9 MiB |

같은 INT8 모델 기준 PyTorch 대비 **약 21.5× 적은 메모리**.

## 3) 콜드스타트 (프로세스 기동 → 로드 → 1회 추론) — 배포 이득

| 실행기 | p50 벽시계 |
|--------|------------|
| **C++ INT8** | **6.9 ms** |
| PyTorch full INT8 fake-quant | 772 ms |
| PyTorch FP32 | 768 ms |

첫 응답까지 **약 112× 빠름** (PyTorch는 import·가중치 로드가 지배적).

## 4) 정상 상태 지연 (이미 로드된 뒤, batch 1)

| 실행기 | p50 | mean | p99 | max |
|--------|-----|------|-----|-----|
| C++ INT8 엔진 | 2.33 | 2.36 | 2.70 | 2.80 |
| PyTorch full INT8 fake-quant (동일 패키지) | 1.56 | 1.64 | 2.41 | 2.61 |
| NumPy 정수 정답지 (동일 산술) | 37.49 | 37.50 | 38.37 | 38.43 |
| PyTorch FP32 (참고, 다른 모델) | 0.93 | 1.00 | 1.44 | 1.98 |

이 Mac에서의 해석:
- Apple Silicon Accelerate/AMX 때문에 PyTorch FP32/fake-quant 커널이 매우 빠르고, 여기 C++는 **plain 경로**(VNNI/AMX INT8 없음).
- 그래도 **같은 산술의 NumPy 정답지 대비 ~16× 빠름**.
- **AMD Ryzen + AVX-512 VNNI** (`RQ2_TABLE.md`)에서는 C++ p50 **0.63 ms** vs PyTorch FP32 1.53 ms → INT8 SIMD가 있으면 순수 지연도 이김.

## 5) 같은 모델에서의 효율 (지연 × 메모리)

| 실행기 | inf/s | inf/s per MiB | latency×RSS |
|--------|-------|---------------|-------------|
| **C++ INT8** | 429 | **46.6** | **21.4** |
| PyTorch INT8 fake-quant | 639 | 3.2 | 310 |
| PyTorch FP32 | 1072 | 5.4 | 184 |

메모리 정규화 처리량 **약 14.5× 유리**.

## 6) 배포 크기

| 항목 | 크기 |
|------|------|
| C++ 바이너리 | 212 KiB |
| INT8 패키지 | 303 KiB |
| **C++ 배포 묶음 (바이너리+패키지)** | **약 514 KiB** |
| FP32 체크포인트만 | 1.2 MiB (+ PyTorch 설치 전체) |

## 발표용 한 줄

**같은 INT8 패키지**에서 C++ 엔진은 답을 유지한 채(bit-exact), **메모리 ~22× · 콜드스타트 ~112× · 효율(inf/s/MiB) ~14×**로 PyTorch 경로보다 효율적이다.  
Apple Silicon에서의 정상 상태 ms는 PyTorch가 앞설 수 있고, **순수 지연 우위는 x86 VNNI 결과(`RQ2_TABLE`)로 보완**하면 논리가 완성된다.

원시 수치: `runs/rq2_fair/fair_compare.json`, `runs/rq2_fair/fair_extra.json`.
