<!-- RQ2 PR 설명과 같은 내용. 숫자 표는 artifacts/reports/RQ2_TABLE_ko.md (한국어) / RQ2_TABLE.md (영어). -->

# RQ2 요약: C++ INT8 엔진 — bit-exact 검증, AVX-512 VNNI 가속, 지연·메모리·크기 측정

### 무엇을 했나

- **98.72% 설정(채널별 p99.9 활성 스케일)을 C++ 엔진에 반영함.**
  - 확인해 보니 이 스케일은 `recover_full_int8.py`가 **FP32 체크포인트**로 캘리브한 값이었음. 그래서 QAT 백본으로 만든 기존 `int8_package/`와는 짝이 맞지 않음.
  - `scripts/export_full_int8_package.py`로 FP32 체크포인트와 p99.9 스케일을 합쳐 `artifacts/int8_package_full_p999/`를 새로 만듦.
- **채널별 정답지(NumPy 정수 레퍼런스)를 추가함:** `scripts/int_ref_per_channel.py`
  - `quantize/int_ref.py`는 활성 스케일을 레이어당 1개만 받아서 채널별 설정을 검증할 수 없었음.
  - 팀 규칙에 따라 `quantize/`는 수정하지 않고 `scripts/`에 따로 둠.
  - 계산 순서는 `docs/ROUNDING.md` 5번을 float 덧셈 순서까지 고정함 (`docs/HANDOFF_CPP.md`).
- **엔진 (`engine/`):**
  - 버퍼는 시작할 때 한 번만 잡음. 추론 중 heap 할당 없음 (제안서의 static memory).
  - 레이어별 int8 덤프(`--dump-dir`)와 벤치 모드(`--bench`)를 추가함.
  - 순수 C++ 최적화: im2col + 출력 채널 묶음. 34 ms에서 1.85 ms로 줄임.
  - **AVX-512 VNNI 커널** (`engine/vnni_kernels.hpp`):
    - conv2–5: `vpdpbusd` (입력이 ReLU 뒤라 0 이상)
    - conv1: `vpdpwssd` (입력에 음수 가능)
    - 1.85 ms에서 **0.63 ms**로 줄임. VNNI 없는 CPU에서는 순수 C++ 경로로 자동 전환되고, 결과는 비트까지 같음.
- **검증·벤치 스크립트:**
  - `verify_cpp_engine.py`: 경로를 `artifacts/`로 맞추고 `--layers`(레이어별 비교), `--torch-check`(PyTorch 시뮬레이터와 비교) 옵션을 추가함.
  - `benchmark_rq2.py`: 벤치를 돌리고 표를 생성함. 영어판 `artifacts/reports/RQ2_TABLE.md`, 한국어판 `RQ2_TABLE_ko.md`.
    측정 원본 숫자는 `artifacts/reports/rq2_raw/`.
  - `benchmark_fair_int8.py`: **같은 INT8 패키지**에서 C++ vs PyTorch fake-quant vs NumPy를 공정 비교 → `RQ2_FAIR_COMPARE(_ko).md`.
  - `eval_cpp_accuracy.py`: test 데이터가 있을 때 정확도를 잼. test 파일만 있어도 됨.
  - `benchmark_gpu.py`, `run_rq2_colab.sh`: Colab(T4)에서 GPU 비교 행과 다른 CPU에서의 벤치를 한 번에 측정.
- **문서:** README, `docs/HANDOFF_CPP.md`, `docs/TEAM_GUIDE.md`(RQ2·RQ3 상태), `docs/ROUNDING.md`를 업데이트함.
- `quantize/`와 학습 코드는 수정하지 않음.

### 결과

**공식 SOC test set (2425장, RQ1과 같은 test 칩)**

| | 결과 |
|---|---|
| **C++ 엔진 test 정확도** | **98.72%** (2394/2425) — RQ1의 98.72%와 동일 |
| **test 사진 중 logits 비트 일치** (제안서 지표) | **2425/2425 (100%)** |
| PyTorch 시뮬레이터와 argmax 일치 | 100% |

test 칩은 팀 드라이브의 `aconvnet_128.tgz` (Git 밖). `python scripts/eval_cpp_accuracy.py --data-dir processed/aconvnet_128`

**정확성 (C++ vs NumPy 정답지, 데이터 없이 랜덤 입력)**

| 설정 | 입력 | logits 비트 일치 | 레이어별 int8 텐서 | argmax 일치 |
|---|---|---|---|---|
| full INT8, 채널별 p99.9 (98.72% 설정) | stress (256) | **256/256** | 5개 전부 일치 | 100% |
| full INT8, 채널별 p99.9 (98.72% 설정) | signed (128) | **128/128** | 5개 전부 일치 | 100% |
| full INT8, 옛 per-tensor 스케일 | stress / signed | 256/256, 128/128 | 전부 일치 | 100% |
| weight_only (FP32 활성) | stress (256) | 0/256 (차이 ≤ 7.6e-5) | — | 100% |

- 입력 구성:
  - stress: 절반은 INT8 범위를 넘어 잘리는 값, 일부는 전부 0인 입력
  - signed: 음수가 섞인 입력
- VNNI 빌드, 순수 C++ 빌드, `-O2` 빌드 모두 결과가 같음.
- 98.72%를 낸 PyTorch fake-quant 코드(`PTQAConvNet`)와도 argmax가 100% 일치함 (logit 차이 최대 0.02).
- weight_only는 FP32 덧셈 순서 차이로 생기는 반올림 차이임. bit-exact 대상은 full INT8.

**지연 (batch 1, CPU, 2000회 측정, 단위 ms)**

| | p50 | 평균 | p99 | 최악(max) |
|---|---|---|---|---|
| **C++ INT8, VNNI (98.72% 설정)** | **0.63** | **0.65** | **1.03** | **1.97** |
| C++ INT8, 순수 C++ (98.72% 설정) | 1.85 | 1.90 | 3.20 | 3.82 |
| C++ INT8, VNNI (옛 per-tensor 스케일) | 0.61 | 0.62 | 1.01 | 2.10 |
| PyTorch FP32, 1 thread | 1.53 | 1.60 | 3.00 | 3.42 |
| PyTorch FP32, 16 threads | 1.12 | 1.65 | 9.44 | 77.87 |
| PyTorch FP32, **GPU (Colab Tesla T4)** | 0.48 | 0.51 | 0.90 | 1.49 |

**메모리·크기**

| | C++ INT8 | PyTorch FP32 |
|---|---|---|
| 프로세스 최대 메모리 (RSS) | **13.7 MB** | 256 MB (그중 torch import만 237 MB) |
| 모델 파라미터 | **299 KB** | 1.19 MB (**3.96배**) |
| 실행에 필요한 것 | 실행 파일 305 KB + 패키지 | Python + PyTorch |

측정 PC: AMD Ryzen 7 7840U (AVX-512 VNNI 있음), WSL2. GPU 행은 Colab Tesla T4에서 같은 방식(batch 1, 동기화 포함)으로 측정.

**다른 CPU에서 (Colab Intel Xeon 2.0 GHz, AVX-512 VNNI 없음 → 순수 C++ 경로)**

| | p50 (ms) |
|---|---|
| C++ INT8 (98.72% 설정, 순수 C++) | 6.69 |
| C++ INT8 (옛 per-tensor) | 5.58 |
| PyTorch FP32, 1 thread | 3.07 |
| PyTorch FP32, 2 threads | 3.02 |

- 이 CPU에서도 C++ = NumPy 정답지 **bit-exact** (logits 32/32, 레이어 5개 전부), PyTorch 시뮬레이터와 argmax 100%.
- AMD → Intel로 CPU가 바뀌어도 결과가 비트까지 같음.

**공정 비교 (같은 INT8 패키지, 실행기만 다름) — Apple M4 Pro**

기존 표는 C++ INT8 vs PyTorch **FP32**라 양자화와 런타임이 섞인다. `scripts/benchmark_fair_int8.py`로 **동일 `int8_package_full_p999`** 위에서 C++ / PyTorch full-INT8 fake-quant / NumPy 정답지를 맞댔다. 상세: `artifacts/reports/RQ2_FAIR_COMPARE_ko.md`.

| 지표 | C++ INT8 | PyTorch 같은 INT8 (fake-quant) | 배율 |
|---|---|---|---|
| Peak RSS | **9.2 MiB** | 198 MiB | **~22× 절약** |
| 콜드스타트 (기동+로드+1회) | **6.9 ms** | 772 ms | **~112×** |
| 효율 (inf/s per MiB) | **46.6** | 3.2 | **~14×** |
| 정상 상태 p50 (이미 로드) | 2.33 ms | 1.56 ms | (이 Mac은 PyTorch 유리) |
| vs NumPy 동일 산술 p50 | 2.33 ms | — | NumPy 37.5 ms → C++ **~16×** |
| bit-exact / 동일 argmax | 128/128 | 일치 | 답 유지 |

→ **엔진 효용**의 공정 근거는 “같은 모델에서 메모리·콜드스타트·효율”이다. 순수 ms 우위는 VNNI x86(`RQ2_TABLE`)에서 성립하고, INT8 SIMD가 없으면 정상 상태 지연은 PyTorch가 앞설 수 있다(정직하게 표기).

### 해석

- **정확성:** C++ 엔진은 test 2425장 전부에서 정답지와 비트 단위로 같은 답을 내고, test 정확도 98.72%로 RQ1을 그대로 재현함. PyTorch 없이 같은 결과를 낸다는 RQ2의 정확성 질문에 "예".
- **속도: VNNI 있는 CPU에서는 C++ INT8이 PyTorch FP32보다 빠름.**
  - 1 thread 대비 약 **2.4배**, 16 threads 대비 약 1.8배 (p50 기준). C++는 단일 스레드임.
- **같은 INT8 모델끼리 보면:** 메모리·콜드스타트·배포 크기가 엔진의 핵심 이득이고, 정상 상태 ms는 하드웨어(INT8 SIMD)에 달림 (`RQ2_FAIR_COMPARE_ko.md`).
- **INT8 속도 이득은 INT8 전용 명령어가 있어야 나옴.**
  - 같은 엔진에서 VNNI만 빼면 1.85 ms로 PyTorch(oneDNN 최적화 커널)보다 느림.
  - 즉 "INT8이면 자동으로 빠르다"가 아니라, **정수 연산을 한 번에 처리하는 하드웨어 명령어를 써야 속도 이득이 난다**는 게 결과임.
- **GPU와 비교:** T4 GPU(PyTorch FP32)는 p50 0.48 ms. C++ INT8은 CPU 1코어로 0.63 ms라 GPU에 근접함 (기계가 달라 참고용).
  - GPU를 쓰려면 GPU와 CUDA, PyTorch가 필요하지만, C++는 CPU와 실행 파일 하나면 됨.
- **VNNI가 없는 CPU(Colab Xeon)에서는 C++가 PyTorch보다 약 2배 느림** (6.7 vs 3.1 ms). 위 결론("속도 이득은 INT8 전용 명령어가 있어야")을 다른 기계에서도 확인함.
- **최악 지연이 안정적임.**
  - C++ 최악 1.97 ms, PyTorch는 1 thread 3.42 ms, 16 threads 77.9 ms.
  - 멀티스레드 PyTorch는 가끔 크게 튐. 제안서 서론의 "예측 가능한 동작"에 C++ 쪽이 유리함.
- **메모리와 크기:** 메모리 약 19배, 모델 약 4배 작음. PyTorch 메모리의 대부분은 프레임워크 자체임.
- **채널별 스케일의 비용은 거의 없음:** 98.72% 설정 0.63 ms vs 옛 per-tensor 설정 0.61 ms. 정확도는 47.75%에서 98.72%로 오름.

### 발견한 문제 (확인 필요)

1. **채널별 정답지의 위치:** 팀 규칙상 `quantize/`를 수정하지 않아서, 채널별 정답지는 `scripts/int_ref_per_channel.py`에 따로 있음. `quantize/int_ref.py`로 옮겨도 되고 그대로 둬도 동작은 같음.
2. **`quantize/rounding.py::quantize_symmetric`의 오버플로:**
   - int32로 먼저 바꾼 뒤 clip해서, `|x/scale| ≥ 2^31`이면 오버플로가 남 (1.0 / 7.9e-11 → 127이어야 하는데 -128).
   - p99.9 스케일 중 캘리브 때 죽어 있던 채널(conv2 3개, conv3 1개)은 스케일이 7.9e-11이라, 음수 섞인 입력에서 실제로 걸렸음.
   - logits와 정확도에는 영향이 없었음 (이 채널의 기여가 거의 0). 그래도 `ROUNDING.md` 규칙(round → clip)과 다름.
   - C++와 채널별 정답지는 규칙대로 구현했고, `ROUNDING.md`에 주의 문구를 추가함.
   - 실제 test 결과(98.72%, 2425장 bit-exact)에는 영향 없음. 실제 SAR 입력은 0 이상이라 거의 일어나지 않음. 기록용.

### 한계

- 측정은 노트북(WSL2)과 Colab에서 한 번씩만 함. 특히 최악값은 OS 스케줄링에 따라 흔들릴 수 있음. GPU는 다른 기계라 직접 비교가 아님. 임베디드 보드 측정은 하지 않음.
- VNNI 커널은 AVX-512 VNNI가 있는 x86 CPU(최근 Intel·AMD Zen4)에서만 빠름. ARM 보드에서는 순수 C++ 경로로 돌고, 거기서는 해당 CPU의 int8 명령어(예: ARM `sdot`)로 따로 구현해야 함.
- `-march=native`로 빌드하면 빌드한 CPU 계열에서만 실행됨. 다른 PC에서는 `OPTFLAGS="-O2" bash engine/build.sh`로 빌드 (결과 동일).
- 멀티스레드는 쓰지 않음.
- **정답지의 독립성:** 채널별 정답지(`scripts/int_ref_per_channel.py`)는 C++ 엔진과 같은 작업에서 만듦. 둘이 같은 실수를 할 가능성을 줄이려고, 별도로 만든 PyTorch 시뮬레이터(`PTQAConvNet`)와도 비교함 → test 2425장 argmax 100% 일치, 정확도 98.72%로 RQ1 결과와 동일.
- **속도 비교의 조건:** PyTorch 시간에는 Python 호출 오버헤드가 포함되고, PyTorch 쪽은 FP32임 (제안서 기준). PyTorch INT8(fbgemm)이나 LibTorch(C++)와는 비교하지 않음.

### 추가로 가능한 것 (선택)

| 있으면 | 할 수 있는 것 | 걸리는 시간 |
|---|---|---|
| 다른 PC나 보드 (라즈베리파이 등) | 같은 벤치를 다른 하드웨어에서 측정 (ARM은 순수 C++ 경로) | 반나절 |
| 여유 시간 | 멀티스레드, ARM `sdot` 커널 | 1~2일 |

### 재현

```bash
conda activate dl_project          # numpy + torch (CPU)
bash engine/build.sh
python scripts/export_full_int8_package.py        # int8_package_full_p999/ 다시 만들 때만
python scripts/verify_cpp_engine.py --int8-dir artifacts/int8_package_full_p999 --mode full_int8 --layers --torch-check
python scripts/verify_cpp_engine.py --mode full_int8 --layers
python scripts/verify_cpp_engine.py --mode weight_only
python scripts/benchmark_rq2.py                   # -> artifacts/reports/RQ2_TABLE.md (VNNI 없는 버전도 같이 측정)
# test 정확도 + test set bit-exact (팀 드라이브 aconvnet_128.tgz를 processed/에 풀기):
python scripts/eval_cpp_accuracy.py --data-dir processed/aconvnet_128
```
