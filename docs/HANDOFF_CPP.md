# C++ INT8 엔진 (RQ2, 성우)

팀 전체 설명은 `docs/TEAM_GUIDE.md`. **무엇을 했고 결과가 어떤지: `docs/RQ2_SUMMARY.md`.**
결과 표: `artifacts/reports/RQ2_TABLE_ko.md` (한국어) / `RQ2_TABLE.md` (영어), 측정 원본: `artifacts/reports/rq2_raw/`.

## 상태 (2026-12-05)

| 항목 | 상태 |
|------|------|
| 빌드 | ✅ `bash engine/build.sh` |
| full INT8, 채널별 p99.9 스케일 (98.72% 설정) bit-exact | ✅ 256 + 128(음수 입력)개 logits, 레이어별 int8 텐서 전부 일치 |
| full INT8, 옛 per-tensor 스케일 bit-exact | ✅ 256 + 128개 |
| VNNI 빌드 / 순수 C++ 빌드 / `-O2` 빌드 | ✅ 셋 다 같은 결과 (bit-exact) |
| weight_only (FP32 활성) | argmax 100%, 차이 ≤ 1e-4 (float 덧셈 순서 차이, 정상) |
| PyTorch fake-quant(98.72% 낸 코드)와 비교 | argmax 100% 일치 |
| 지연·메모리·크기 벤치 | ✅ `scripts/benchmark_rq2.py` — p50 0.63 ms (PyTorch 1 thread 1.53 ms) |
| test 전체 정확도 (C++) | ✅ **98.72%** (2394/2425), test 2425장 전부 NumPy 정답과 bit-exact — `scripts/eval_cpp_accuracy.py --data-dir processed/aconvnet_128` (팀 드라이브의 `aconvnet_128.tgz`) |

## 패키지 두 개

| 경로 | 백본 | 활성 스케일 | 용도 |
|------|------|-------------|------|
| `artifacts/int8_package_full_p999/` | **FP32** `fp32_chen_seed12321.pt` | 채널별 p99.9 (`act_scales/*.npy`) | **RQ2 메인 (98.72%)** |
| `artifacts/int8_package/` | QAT weight-only | `manifest.json`의 옛 max-abs (47.75%) | weight_only, 레거시 비교 |

p99.9 스케일은 `recover_full_int8.py`가 **FP32 체크포인트**로 캘리브했다. 그래서 98.72% 설정의 가중치도
FP32 체크포인트에서 뽑아야 한다. 다시 만들려면:

```bash
python scripts/export_full_int8_package.py   # fp32 ckpt + full_int8_p999_ch.pt -> int8_package_full_p999/
```

## 실행

```bash
bash engine/build.sh                         # -O3 -march=native -ffp-contract=off

# bit-exact 검증 (데이터 불필요, 랜덤 입력 자동 생성)
python scripts/verify_cpp_engine.py --int8-dir artifacts/int8_package_full_p999 --mode full_int8 --layers --torch-check
python scripts/verify_cpp_engine.py --mode full_int8 --layers
python scripts/verify_cpp_engine.py --mode weight_only

# 벤치 + RQ2 표 생성 -> artifacts/reports/RQ2_TABLE.md
python scripts/benchmark_rq2.py

# test 정확도 + test set bit-exact (팀 드라이브 aconvnet_128.tgz를 processed/에 풀기)
python scripts/eval_cpp_accuracy.py --data-dir processed/aconvnet_128
```

CLI: `engine/build/aconvnet_int8 --package DIR --input X.npy [--output Y.npy] [--mode weight_only|full_int8] [--dump-dir DIR] [--bench N --warmup W]`.
패키지에 `act_scales/in.npy`가 있으면 채널별, 없으면 `manifest.json`의 per-tensor 스케일을 쓴다.

## 산술 계약 (채널별 full INT8)

`docs/ROUNDING.md` 5번을 계산 순서까지 고정한 것. C++ `engine/aconvnet_engine.cpp`와
NumPy `scripts/int_ref_per_channel.py`가 똑같이 한다.

```
x_q[c] = clip(round_half_even(float64(x[c]) / float64(s_in[c])), -128, 127)
acc_c  = Σ_{dy,dx} int32(x_q[c]) * int32(w_q[oc,c])                 int32, 입력 채널별
mult_c = float32(float64(s_in[c]) * float64(s_w[oc]))
total  = 0f; for c 오름차순: total = total + float32(acc_c) * mult_c   float32
y[oc]  = total + bias[oc]
```

- `quantize/int_ref.py::forward_full_int8`은 레이어당 스케일 하나만 받으므로, 채널별 정답은 `scripts/` 쪽에 따로 뒀다 (`quantize/`는 수정하지 않음).
- **clip은 int 변환 전에.** `quantize/rounding.py`는 int32로 먼저 바꾼 뒤 clip해서 `|x/scale| ≥ 2^31`이면 오버플로 (-128이 나옴).
  p99.9 패키지의 죽은 채널(스케일 7.9e-11; conv2 3개, conv3 1개)에서 실제로 걸린다. C++와 `int_ref_per_channel.py`는 규칙대로 round → clip → cast.
- `-ffp-contract=off`는 빼면 안 된다 (FMA 합치기가 반올림을 바꿈). `-O2`/`-O3 -march=native`, VNNI 유무 모두 bit-exact 확인.

## 엔진 구조

- `Engine` 생성자에서 버퍼를 한 번만 잡는다. 추론 중 heap 할당 없음 (작업 메모리 약 5.4 MiB).
- **AVX-512 VNNI 경로** (`engine/vnni_kernels.hpp`, CPU가 지원하면 자동):
  - conv2–5: 입력이 ReLU 뒤라 0 이상 → `vpdpbusd` (uint8×int8 4개씩 int32 누적). 출력이 큰 conv2·3은 위치 방향, 작은 conv4·5는 출력 채널 방향으로 벡터화.
  - conv1: 입력에 음수가 있을 수 있음 → int16 2개씩 `vpdpwssd`.
  - 정수 누적은 순서와 무관하게 정확하고, float 변환·합산은 위 계약 순서 그대로 (mul, add 따로) → bit-exact.
- **순수 C++ 경로** (VNNI 없는 CPU, 또는 `CXXFLAGS="-DACONV_NO_VNNI"`): im2col + 출력 채널 4개 묶음 / 출력 채널 방향 벡터화, 컴파일러 자동 벡터화. 결과 동일.
- weight_only(FP32 활성)는 VNNI 경로 없음. 멀티스레드 없음.
- 속도 (p50, 98.72% 설정): 처음 34 ms → 순수 C++ 1.85 ms → VNNI 0.63 ms.

## 레이어 덤프 키

full_int8: `input_q`, `after_conv1_q` … `after_conv4_q`, `logits` (`--dump-dir`, `verify_cpp_engine.py --layers`).
