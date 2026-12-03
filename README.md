# Chronos-2 공변량 기반 시계열 예측 (일간 / 주간 / 월간)

[Chronos-2](https://github.com/amazon-science/chronos-forecasting)(`amazon/chronos-2`, 120M)로
**타깃 시계열 1개 + 다른 시계열 변수(공변량)들**을 함께 넣어 타깃의 미래를 예측합니다.
일간 데이터 파일 하나를 받아 **일간 / 주간 / 월간**으로 리샘플링한 뒤 각각 예측하고,
백테스트로 정확도를 평가하며, 결과를 CSV와 그래프로 저장합니다.

Chronos-2는 사전학습된 모델이라 **별도 학습(fit) 없이 바로 예측(zero-shot)**합니다.

## 1. 설치

```bash
pip install -r requirements.txt
```

- 첫 실행 때 Hugging Face에서 모델 가중치(약 480MB)를 자동으로 내려받습니다.
- CPU로도 충분히 빠릅니다 (샘플 데이터 기준 일/주/월 예측과 백테스트 전체가 약 10초).
  GPU를 쓰려면 [pytorch.org](https://pytorch.org)에서 CUDA 버전 torch를 먼저 설치하세요. 그러면 자동으로 GPU를 사용합니다.

## 2. 빠른 시작 (샘플 데이터)

```bash
python make_sample_data.py
```

```bash
python chronos2_forecast.py \
    --data data/sample_daily.csv --date-col date --target target \
    --past-covariates leading_index fx_rate \
    --future-covariates policy_rate --future-data data/sample_future_covariates.csv \
    --horizons D=30 W=12 M=6 \
    --output-dir outputs
```

## 3. 내 데이터로 실행

### 입력 데이터 형식 (일간, csv / xlsx / parquet)

날짜 컬럼 1개 + 타깃 + 공변량 컬럼들 (wide 형식):

```
date,       target, leading_index, fx_rate, policy_rate
2019-01-02, 86.29,  0.305,         1206.75, 1.75
2019-01-03, 86.70,  0.121,         1204.10, 1.75
...
```

### 공변량 두 종류

| 종류 | 지정 옵션 | 의미 | 예시 |
|---|---|---|---|
| **과거 공변량** (past-only) | `--past-covariates` | 과거값만 알 수 있는 변수. 모델이 과거 패턴·관계만 활용 | 다른 종목 주가, 환율, 선행지표 |
| **미래 공변량** (known future) | `--future-covariates` + `--future-data` | 예측 구간의 값도 **확정적으로** 알고 있는 변수 | 공표된 금리 일정, 휴일, 계획된 프로모션 |

- `--past-covariates`를 **생략**하면 타깃과 미래 공변량을 뺀 **숫자형 컬럼 전부**를 과거 공변량으로 씁니다.
  `--past-covariates`만 쓰고 값을 비우면 과거 공변량을 쓰지 않습니다.
- 미래 공변량은 **과거 데이터 파일에도 같은 컬럼이 있어야** 하고(과거값), 미래값은 `--future-data` 파일에 넣습니다:

```
date,       policy_rate
2026-12-04, 3.00
2026-12-07, 3.00
...
2027-12-31, 3.25
```

미래 파일은 일간 기준이며, 가장 긴 예측 구간(예: 월간 6개월 뒤 월말)까지 값이 있어야 합니다. 모자라면 필요한 날짜를 알려주는 에러가 납니다.

## 4. 처리 방식

1. **일간 빈도 자동 판단**: 주말 데이터가 거의 없으면 영업일(`B`), 있으면 달력일(`D`)로 봅니다 (`--daily-freq`로 직접 지정 가능).
   Chronos-2는 타임스탬프에 빈틈이 없어야 하므로 휴일 같은 빠진 날은 **직전 값으로 채웁니다** (`--fill-method none`이면 결측으로 두고 Chronos-2가 처리).
2. **리샘플링**: 주간·월간은 기간의 **마지막 값(last)**으로 집계합니다.
   - 주간: 영업일 데이터면 금요일 마감(`W-FRI`), 달력일 데이터면 일요일 마감(`W-SUN`)
   - 월간: 월말(`ME`)
3. **아직 끝나지 않은 마지막 주/월은 제외**합니다. 예를 들어 데이터가 12/3(목)에 끝나면 12월의 "last"는 월말 값이 아니기 때문입니다.
   이 경우 12월 말이 예측 구간의 첫 시점이 됩니다. 그대로 쓰려면 `--keep-incomplete-period`를 붙이세요.
4. **예측**: `Chronos2Pipeline.predict_df()`에 타깃 + 공변량을 넣어 분위수 예측(기본 10% / 50% / 90%)을 받습니다.

## 5. 백테스트 (정확도 평가)

최근 구간을 겹치지 않는 `--backtest-windows`개(기본 3) 창으로 떼어 내고, 각 창 직전까지의 데이터로 예측한 뒤 실제값과 비교합니다 (rolling-origin).
세 가지 모델을 비교합니다.

| 모델 | 설명 |
|---|---|
| `chronos2_covariates` | Chronos-2 + 공변량 (이 코드의 본 모델) |
| `chronos2_univariate` | Chronos-2, 타깃만 사용 → **공변량이 실제로 도움이 되는지** 확인용 |
| `naive_last_value` | 마지막 값을 그대로 유지 → 최소 기준선 (가격류 시계열에서 의외로 강력함) |

지표: `MAE`, `RMSE`, `MAPE(%)`, `coverage_80(%)` (실제값이 10~90% 예측구간 안에 든 비율, 80%에 가까울수록 좋음),
`MAE_vs_naive` (naive 대비 MAE 비율, **1보다 작아야 기준선보다 나음**).

> 주의: 백테스트에서 미래 공변량은 해당 구간의 **실제값**을 넣습니다. 실제 운용에서 그 값이 확정된 값이 아니라 *예측치*라면
> 백테스트 성능이 실제보다 좋게 나올 수 있습니다. 미래값이 불확실한 변수는 과거 공변량으로 지정하세요.

## 6. 출력 파일 (`--output-dir`)

| 파일 | 내용 |
|---|---|
| `forecast_{daily,weekly,monthly}.csv` | 예측 결과: `timestamp`, `median`, `q10`, `q90` (+ 사용한 미래 공변량 값) |
| `forecast_{...}.png` | 과거값 + 예측 중앙값 + 10~90% 예측구간 그래프 |
| `backtest_metrics.csv` | 주기 × 모델별 백테스트 지표 |
| `backtest_predictions_{...}.csv` | 백테스트 창별 예측값 vs 실제값 |
| `backtest_{...}.png` | 백테스트 그래프 |
| `history_{...}.csv` | 모델에 실제로 들어간 리샘플링된 과거 데이터 (점검용) |
| `summary.json` | 설정, 주기별 구간 정보, 지표 요약 |

## 7. 주요 옵션

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--data` | (필수) | 일간 데이터 파일 |
| `--target` | (필수) | 예측할 컬럼 |
| `--date-col` | `date` | 날짜 컬럼 |
| `--past-covariates` | 자동 | 과거 공변량 컬럼들 |
| `--future-covariates` / `--future-data` | 없음 | 미래 공변량 컬럼들 / 그 미래값 파일 |
| `--freqs` | `D W M` | 예측할 주기 (일부만 가능, 예: `--freqs W M`) |
| `--horizons` | `D=30 W=12 M=6` | 주기별 예측 스텝 수 |
| `--backtest-windows` | `3` | 백테스트 창 수 (`--no-backtest`로 생략) |
| `--daily-freq` | `auto` | `D`(달력일) / `B`(영업일) |
| `--fill-method` | `ffill` | 빠진 날 처리 (`ffill` / `none`) |
| `--keep-incomplete-period` | 꺼짐 | 미완성 마지막 주/월 유지 |
| `--quantiles` | `0.1 0.5 0.9` | 예측 분위수 (0.5는 항상 포함) |
| `--model` | `amazon/chronos-2` | `autogluon/chronos-2-small`(28M, 더 빠름) 등 |
| `--device` | `auto` | `cuda` / `cpu` / `mps` |
| `--context-length` | 모델 최대(8192) | 사용할 과거 길이 제한 |

## 8. 파이썬에서 직접 호출

```python
from pathlib import Path
from chronos2_forecast import Config, run

cfg = Config(
    data_path=Path("data/sample_daily.csv"),
    target="target",
    past_covariates=["leading_index", "fx_rate"],
    future_covariates=["policy_rate"],
    future_data_path=Path("data/sample_future_covariates.csv"),
    horizons={"D": 30, "W": 12, "M": 6},
    output_dir=Path("outputs"),
)
run(cfg)
```
