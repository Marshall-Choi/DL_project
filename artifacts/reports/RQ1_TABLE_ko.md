# RQ1 — 양자화 정확도 (Chen SOC, seed 12321)

영어판: `RQ1_TABLE.md`. 발표 대본·PPT 안내는 `docs/RQ1_SUMMARY.md`.

**연구 질문.** compact CNN을 INT8로 줄이면 정확도가 얼마나 떨어지는가? QAT가 PTQ보다 나은가?

## 베이스라인 (비교 기준 — 발표에서 먼저 말할 것)

| 항목 | 설정 |
|------|------|
| 모델 | Chen A-ConvNet (전합성곱, FC 없음) |
| 데이터 | 공식 MSTAR SOC: 17° 학습 2747 / 15° 시험 2425, 10클래스 |
| 입력 | magnitude+phase, 중앙 88×88 (칩 크기 단서 제거) |
| **베이스라인 지표** | **FP32 test accuracy = 98.64%** |
| 체크포인트 | `artifacts/checkpoints/fp32_chen_seed12321.pt` |

> 교수님이 강조한 **「베이스라인 대비 무엇을 했는지」**  
> 우리는 **새 아키텍처로 점수를 올린 것**이 아니라,  
> **같은 Chen FP32 베이스라인(98.64%)을 유지하면서** INT8로 압축·정수 추론이 가능하게 만든 것이다.

## 방법론 (베이스라인에서 바꾼 것)

아키텍처·SOC split·테스트 칩은 **동일**. 바꾼 것은 **숫자 표현 + 스케일 캘리브레이션**뿐이다.

| 방법 | 가중치 | 활성 | 베이스라인과 차이 |
|------|--------|------|-------------------|
| FP32 (기준) | FP32 | FP32 | 기준 |
| PTQ weight-only | INT8 | FP32 | 학습 후 가중치만 양자화 |
| QAT weight-only | INT8 (STE) | FP32 | fake-quant 넣고 미세 학습 |
| PTQ full INT8 | INT8 | INT8 | 가중치+활성 양자화 |
| 스케일 ablation | — | max vs **p99.9**, tensor vs **channel** | 같은 PTQ, 스케일 규칙만 변경 |

- **PTQ:** FP32로 스케일 캘리브 후 양자화 평가 (추가 학습 거의 없음)
- **QAT:** STE fake-quant로 양자화 오차에 맞춰 미세 학습 (Jacob et al., CVPR 2018)
- **대칭 INT8:** `q = clip(round(x/scale), -128, 127)` (`docs/ROUNDING.md`)

## 핵심 결과표 (공식 SOC)

| 방법 | 가중치 | 활성 | Test acc | FP32 대비 |
|------|--------|------|----------|-----------|
| **FP32 베이스라인** | — | FP32 | **98.64%** | 0.00 pp |
| PTQ | per-channel | FP32 (weight-only) | 98.64% | 0.00 pp |
| PTQ | per-tensor | FP32 (weight-only) | 98.60% | −0.04 pp |
| QAT | per-channel | FP32 (weight-only) | 98.72% | +0.08 pp |
| PTQ | per-channel | INT8 **per-tensor max** | **47.75%** | **−50.89 pp** |
| PTQ | per-channel | INT8 **per-channel p99.9** | **98.72%** | +0.08 pp |

## Full INT8 스케일 ablation (방법론이 성패를 가른 증거)

| 활성 스케일 규칙 | Test acc | FP32 대비 |
|------------------|----------|-----------|
| max, per-tensor | 75.71% | −22.9 pp |
| max, per-channel | 87.71% | −10.9 pp |
| p99.9, per-tensor | 96.54% | −2.1 pp |
| **p99.9, per-channel (채택)** | **98.72%** | **+0.08 pp** |

## 해석 (팀원 PPT에 그대로 쓸 문장)

1. **Weight-only INT8**은 베이스라인과 사실상 동일 → 가중치만 줄여도 SOC 정확도는 유지된다.
2. **Full INT8**에서 나이브 max-abs는 **47.75%로 실패** → “INT8이면 된다”가 아님.
3. **채널별 p99.9 활성 스케일**로 **98.72% 회복** → RQ1의 실질적 개선은 **정확도 상승이 아니라 스케일 설계로 full INT8을 살린 것**.
4. **QAT vs PTQ:** weight-only에서 QAT는 **+0.08 pp**뿐. full INT8 승패는 QAT보다 **캘리브레이션**이 결정.

**발표용 한 줄.**  
*FP32 베이스라인 98.64% 대비, INT8은 스케일만 맞으면 정확도를 잃지 않는다. 실패한 max PTQ(47.75%)를 per-channel p99.9로 98.72%까지 복구한 것이 RQ1의 방법론적 기여다.*

## 슬라이드에 넣을 표 (복붙용)

**표 A — Baseline vs our INT8**

| | FP32 baseline | Full INT8 (ours) |
|--|---------------|------------------|
| Acc | 98.64% | 98.72% |
| What changed | — | INT8 W+A, p99.9 per-ch scales |

**표 B — Failure → fix (가장 중요)**

| Full INT8 scale | Acc |
|-----------------|-----|
| per-tensor max (naive) | 47.75% |
| per-channel p99.9 (ours) | 98.72% |
