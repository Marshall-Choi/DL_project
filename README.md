# DL_project — SAR ATR INT8 파이프라인

UNIST CSE36501 · Chen A-ConvNet + **INT8 양자화** + **C++ 추론 (NumPy bit-exact)**

**Repository:** https://github.com/Marshall-Choi/DL_project

| 팀원 | 담당 | 지금 할 일 |
|------|------|------------|
| 무열 최 | RQ1 양자화 | **완료** (`artifacts/`) |
| 이성우 | RQ2 C++ 엔진 | **완료** — C++ test 98.72%, test 2425장 bit-exact (`artifacts/reports/RQ2_TABLE_ko.md`) |
| 임현석 | RQ3 평가 정직성 | **완료** (PR #1) — split별 FP32 from scratch 재학습 (`artifacts/reports/RQ3_TABLE.md`) |

**팀원 상세 안내 (필독):** [`docs/TEAM_GUIDE.md`](docs/TEAM_GUIDE.md)  
ViT는 하지 않음.

---

## 프로젝트가 말하는 이야기

1. **메인:** MSTAR SOC에서 10종 분류 CNN을 **INT8**로 줄이고(**RQ1**), **PyTorch 없이 C++**로 같은 답을 내게 한다(**RQ2**).
2. **부록(RQ3):** 「98%」가 **쉬운 train/test 나누기** 때문에 부풀지 않았는지 확인한다.  
   → 현석은 **양자화 안 함.** split만 바꿔 **FP32를 처음부터 다시 학습**해 표를 만든다.  
   → 무열이 준 `.pt`로 **이어 학습하는 게 아님** (공식 98.64%는 **비교 기준 숫자**).

```
RQ1 (무열) INT8 정확도     ─┐
RQ2 (성우) C++ 속도·일치   ─┼─ 메인 제출
RQ3 (현석) split FP32 표   ─┘   「SOC 점수가 정직한가」
```

---

## 결과 요약 (공식 SOC, seed 12321)

표: [`artifacts/reports/RQ1_TABLE.md`](artifacts/reports/RQ1_TABLE.md) · [`RQ1_TABLE_ko.md`](artifacts/reports/RQ1_TABLE_ko.md) · 발표팩 [`docs/RQ1_SUMMARY.md`](docs/RQ1_SUMMARY.md)

| 설정 | test acc |
|------|----------|
| FP32 | **98.64%** |
| INT8 weight-only PTQ/QAT | ~98.6–98.72% |
| INT8 full (채널별 p99.9 활성 스케일) | **98.72%** |
| INT8 full (max 활성 스케일, 구버전) | ~48% — 사용 금지 |

### RQ2 — C++ 엔진 (98.72% 설정, batch 1, CPU)

**전체 요약: [`docs/RQ2_SUMMARY.md`](docs/RQ2_SUMMARY.md)** · 표: [`RQ2_TABLE.md`](artifacts/reports/RQ2_TABLE.md) (영어) · [`RQ2_TABLE_ko.md`](artifacts/reports/RQ2_TABLE_ko.md) (한국어) · 사용법: [`docs/HANDOFF_CPP.md`](docs/HANDOFF_CPP.md)

| 항목 | C++ INT8 (CPU 1코어) | PyTorch FP32 (CPU 1 thread) |
|------|----------|-------------------------|
| **test 정확도 (2425장)** | **98.72%** (RQ1과 동일) | 98.64% (FP32) |
| NumPy 정답과 일치 | **test 2425/2425 bit-exact** (+ 랜덤 입력 384개, 레이어별 전부) | — |
| 지연 p50 / 최악 | **0.63 / 1.97 ms** | 1.53 / 3.42 ms |
| 최대 메모리 (프로세스) | **13.7 MB** | 256 MB |
| 모델 크기 | **299 KB** | 1.2 MB |

C++ 단일 스레드, BLAS 없음. INT8 conv는 AVX-512 VNNI 명령어(`vpdpbusd`/`vpdpwssd`) 사용, VNNI 없는 CPU에서는 같은 결과의 순수 C++ 경로. 측정 PC: Ryzen 7 7840U (WSL2).

- **속도:** PyTorch 1 thread보다 **약 2.4배**, 16 threads보다도 약 1.8배 빠름 (p50). VNNI를 빼면 1.85 ms로 PyTorch보다 느림 → **INT8 속도 이득은 INT8 전용 명령어를 써야 나온다.**
- **최악 지연:** C++ 1.97 ms, PyTorch 1 thread 3.42 ms, 16 threads 77.9 ms.
- **GPU (Colab Tesla T4, PyTorch FP32):** p50 0.48 ms. C++ CPU 1코어(0.63 ms)가 GPU에 근접함 (기계가 달라 참고용).
- **다른 CPU (Colab Intel Xeon, VNNI 없음):** 여기서도 bit-exact. 순수 C++ 경로는 6.6 ms로 PyTorch(3.1 ms)보다 느림 → 위 결론과 같음.
- **메모리 약 19배, 모델 크기 약 4배 작음.** 정확도는 C++ 실측 98.72% (RQ1과 동일, test 2425장 전부 NumPy 정답과 비트 일치).

**발견한 문제 (확인 필요, 결과에는 영향 없음):**
1. 채널별 정답지는 `quantize/`를 수정하지 않으려고 `scripts/int_ref_per_channel.py`에 따로 둠. `quantize/int_ref.py`로 옮겨도 되고 그대로 둬도 동작은 같음.
2. `quantize/rounding.py::quantize_symmetric`은 clip 전에 int32로 바꿔서, `|x/scale| ≥ 2^31`이면 오버플로 (127이어야 할 값이 -128).
   p99.9 패키지에서 스케일이 거의 0(7.9e-11)인 죽은 채널(conv2 3개, conv3 1개)에 해당. 실제 test 결과(98.72%, 2425장 bit-exact)에는 영향 없음.

---

## 30초 시작

```bash
git clone git@github.com:Marshall-Choi/DL_project.git && cd DL_project
```

| 역할 | 다음 스텝 |
|------|-----------|
| **성우** | `conda activate dl_project` → `bash engine/build.sh` → `python scripts/verify_cpp_engine.py --int8-dir artifacts/int8_package_full_p999 --mode full_int8 --layers` → `python scripts/benchmark_rq2.py` |
| **현석** | `docs/TEAM_GUIDE.md` 「임현석」절 → split 데이터 준비 → `scripts/train_baseline.py` |
| **보고** | `artifacts/reports/RQ1_TABLE.md` + `RQ2_TABLE.md` + RQ3 표 |

---

## 저장소 구조

```text
artifacts/     모델·INT8·스케일·RQ1/RQ2 표 (Git 포함)
docs/          TEAM_GUIDE, SHARING, ROUNDING, HANDOFF_CPP
engine/        C++ 추론
quantize/      양자화·NumPy ref
scripts/       학습·검증·벤치 (RQ2: verify_cpp_engine, int_ref_per_channel, benchmark_rq2)
models/, mstar/
```

`processed/`·`data/`(학습용 ~9GB)는 **Git 없음**. 현석만 필요 시 서버 경로 또는 `docs/SHARING.md`.

---

## `artifacts/` 핵심

| 경로 | 용도 |
|------|------|
| `checkpoints/fp32_chen_seed12321.pt` | 공식 FP32 (98.64%) — **현석 비교용, fine-tune용 아님** |
| `checkpoints/qat_weight_only.pt` | QAT weight-only |
| `int8_package_full_p999/` | **C++ 메인 패키지 (98.72%)**: FP32 백본 INT8 가중치 + 채널별 p99.9 활성 스케일 (`act_scales/*.npy`) |
| `int8_package/` | QAT 백본 INT8 가중치 + 옛 per-tensor 스케일 (weight_only·레거시 비교용) |
| `act_scales/full_int8_p999_ch.pt` | full INT8 활성 스케일 원본. **FP32 체크포인트로 캘리브됨** → `scripts/export_full_int8_package.py`가 위 패키지로 변환 |

---

## 연구 질문 ↔ 문서

| RQ | 문서 |
|----|------|
| RQ1 | `artifacts/reports/`, `quantize/` |
| RQ2 | `docs/HANDOFF_CPP.md`, `artifacts/reports/RQ2_TABLE.md`, `engine/` |
| RQ3 | `docs/TEAM_GUIDE.md` (임현석 절) |

---

## 참고

Chen et al. TGRS 2016 · Jacob et al. CVPR 2018 · MSTAR Public Release (AFRL SDMS)