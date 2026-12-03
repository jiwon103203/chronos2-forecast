# Chronos-2 공변량 기반 시계열 예측 (일간 / 주간 / 월간)

[Chronos-2](https://github.com/amazon-science/chronos-forecasting)(`amazon/chronos-2`, 120M)로
**타깃 시계열 1개 + 다른 시계열 변수(공변량)들**을 함께 넣어 타깃의 미래를 예측합니다.
일간 데이터 파일 하나를 받아 **일간 / 주간 / 월간**으로 리샘플링한 뒤 각각 예측하고,
백테스트로 정확도를 평가하며 (단변량 Chronos-2, naive, **ARIMA** 기준선과 비교), 결과를 CSV와 그래프로 저장합니다.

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

### 예: 시트별로 변수가 나뉜 엑셀 (KOSPI 예측)

```
data.xlsx
 ├─ Sheet1: Date, kospi
 ├─ Sheet2: Date, vkospi
 ├─ Sheet3: Date, sox
 ├─ ...
 └─ Sheet7: Date, GVSK10YR Index, GVSK3YR Index, ...   (분기 데이터)
```

```bash
python chronos2_forecast.py --data data/data.xlsx --target kospi --output-dir outputs_kospi
```

- 엑셀은 **모든 시트를 날짜 기준으로 병합**합니다 (`--sheets Sheet1 Sheet2`로 일부만 선택 가능).
  시트마다 날짜 컬럼(`Date` 등)이 있으면 되고, 컬럼 이름이 시트 간에 겹치면 `시트명.컬럼명`으로 바뀝니다.
- 날짜 컬럼은 자동으로 찾습니다 (`date`/`Date`/`날짜` 또는 첫 번째 날짜형 컬럼). 다르면 `--date-col`로 지정하세요.
- 실행하면 **변수별 데이터 기간과 원래 주기**를 먼저 보여줍니다. 다음 경우가 표시됩니다.
  - 타깃보다 늦게 시작하는 변수: 그 이전 구간은 결측으로 두고 Chronos-2가 처리
  - 타깃보다 일찍 끝나는 변수 (예: 미국 지표가 하루 늦게 끝남): 마지막 값으로 채움
  - 분기처럼 성긴 주기의 변수: 다음 관측 전까지 직전 값이 유지되는 계단 형태로 들어감
- 한글·공백·괄호가 들어간 컬럼명은 따옴표로 감싸 지정하세요. 예: `--past-covariates vkospi "한국회사채3y스프레드(AA-)"`
- 해외 지수처럼 **수익률이 다음 날 타깃을 앞서 움직이는 변수**는 `--return-covariates`로 수익률 공변량을 추가해 보세요 (아래 "수익률 공변량").

```bash
python chronos2_forecast.py --data data/data.xlsx --target kospi \
    --past-covariates vkospi usdkrw sox --return-covariates sox \
    --horizons D=5 W=1 M=1 --backtest-windows 100 --no-arima --output-dir outputs_kospi
```
- `GVSK10YR Index - GVSK3YR Index`처럼 다른 컬럼으로 계산되는 중복 변수는 빼도 정보 손실이 없습니다.

### 입력 데이터 형식 (일간, csv / xlsx / parquet)

시트 하나일 때는 날짜 컬럼 1개 + 타깃 + 공변량 컬럼들 (wide 형식):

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

미래 파일은 일간 기준이며, 가장 긴 예측 구간(예: 월간 6개월 뒤)까지 값이 있어야 합니다. 모자라면 필요한 날짜를 알려주는 에러가 납니다.

### 수익률 공변량 (`--return-covariates`)

지정한 컬럼의 **로그 수익률** `log(x_t / x_(t-1))`을 `컬럼명_logret`이라는 과거 공변량으로 추가합니다.
일간은 하루 수익률, 주간·월간은 기간 간 수익률입니다.

- 가격 수준값만 넣으면 Chronos-2가 "어제 미국 반도체지수가 오르면 오늘 KOSPI가 오른다" 같은 **수익률 사이의 시차 관계**를
  잘 잡지 못합니다. 이런 관계가 있는 변수는 수익률로 넣는 편이 낫습니다.
- 원래 수준값은 `--past-covariates`에 같이 적었을 때만 함께 들어갑니다. 수익률만 넣으려면 `--past-covariates`에서 빼세요.
- 값이 모두 양수인 숫자형 컬럼만 쓸 수 있고, 타깃·미래 공변량은 지정할 수 없습니다.
- 날짜 정렬에 주의하세요. 예를 들어 미국 지수는 **미국 현지 거래일** 기준이어야 "그날 미국 종가 → 다음 날 한국 장"의 순서가 맞습니다.

## 4. 처리 방식

1. **일간 빈도 자동 판단**: **최근 약 2년** 데이터에 주말이 거의 없으면 영업일(`B`), 있으면 달력일(`D`)로 봅니다 (`--daily-freq`로 직접 지정 가능).
   1998년 이전 한국 증시의 토요일 거래처럼 과거에만 있던 주말 데이터는 판단에 영향을 주지 않으며, 영업일 기준에서는 제외됩니다.
   Chronos-2는 타임스탬프에 빈틈이 없어야 하므로 휴일 같은 빠진 날은 **직전 값으로 채웁니다** (`--fill-method none`이면 결측으로 두고 Chronos-2가 처리).
2. **주간·월간 나누기** (`--period-anchor`, 기본 `auto`): 각 기간의 **마지막 값(last)**을 씁니다.

   | 기준 | 주간 | 월간 | 마지막 주·월이 안 끝났을 때 |
   |---|---|---|---|
   | `calendar` | 금요일 마감(`W-FRI`, 달력일 데이터면 `W-SUN`) | 월말(`ME`) | 그 주·월을 제외 (`--keep-incomplete-period`면 그대로 사용) |
   | `latest` | 마지막 데이터 날짜의 요일로 끝나는 주 (예: 목요일이면 `W-THU`) | 매월 마지막 데이터 날짜와 같은 날 (예: 매월 3일, 없는 날짜는 그 달 말일) | 해당 없음 (항상 마지막 날짜까지 반영) |
   | `auto` | 마지막 주·월이 끝났으면 `calendar`, 아니면 `latest` | | |

   예를 들어 데이터가 12/3(목)에 끝나면 `auto`는 주간을 매주 목요일, 월간을 매월 3일로 나눠 **12/1~12/3 데이터까지 반영**하고,
   예측 시점은 1주 뒤(12/10)·1개월 뒤(1/3)가 됩니다. 주말·휴일에 걸린 시점은 직전 거래일 값을 씁니다.
   예전처럼 금요일·월말 시점이 꼭 필요하면 `--period-anchor calendar`를 쓰세요. 다만 이 경우 주 중간에 실행하면
   그 주의 데이터 없이 지난주 금요일 값에서 예측합니다.
3. **예측**: `Chronos2Pipeline.predict_df()`에 타깃 + 공변량을 넣어 분위수 예측(기본 10% / 50% / 90%)을 받습니다.
4. **컨텍스트 길이** (`--context-length`, 기본 **512**): 모델에 넣는 최근 과거 길이입니다. 모델 최대(8192, 일간 약 30년)를 쓰면
   주가지수처럼 수준이 장기 평균에서 크게 벗어난 시계열에서 예측이 과거 수준 쪽으로 끌려가는 편향이 생겼습니다
   (KOSPI 일간 백테스트에서 1일 뒤 예측이 직전 값보다 평균 2~3% 낮게 나옴). 모델 최대를 쓰려면 `--context-length 0`.
   512는 일간 약 2년, 주간 약 10년, 월간은 전체(데이터가 512개보다 짧음)입니다.

## 5. 백테스트 (정확도 평가)

최근 구간을 겹치지 않는 `--backtest-windows`개(기본 3) 창으로 떼어 내고, 각 창 직전까지의 데이터로 예측한 뒤 실제값과 비교합니다 (rolling-origin).
`backtest_predictions_*.csv`의 `step` 열은 예측 스텝(1 = 시작 시점 다음 첫 시점)이라, 예측 기간별 오차를 따로 볼 수 있습니다.

### 예측 기간끼리 비교할 때: `--backtest-step`

창은 기본적으로 예측 기간(h)만큼씩 겹치지 않게 뒤로 쌓입니다. 그래서 창 100개면 `D=5`는 최근 약 2년, `D=60`은 약 24년을 평가하게 되어
예측 기간끼리 비교할 수 없습니다. `--backtest-step D=5 W=1`처럼 창 간격을 따로 주면 예측 기간과 상관없이
5영업일(1주)마다 시작하는 창 100개, 즉 비슷한 약 2년 구간을 평가합니다 (h가 간격보다 길면 창끼리 겹칩니다).

```bash
python chronos2_forecast.py --data data/data.xlsx --target kospi --past-covariates vkospi usdkrw sox \
    --freqs D W --horizons D=20 W=4 --backtest-windows 100 --backtest-step D=5 W=1 --no-arima --output-dir outputs_h20
```

- 일간 5영업일 = 주간 1주이므로 `D=20`과 `W=4`, `D=60`과 `W=12`는 시작 시점과 목표 날짜가 같아 일간 모델과 주간 모델을 직접 비교할 수 있습니다.
- 창이 겹치면 이웃한 창의 오차가 서로 비슷하게 움직입니다. 창 수만큼 독립적인 표본이 생기는 것이 아니므로,
  예측 기간이 길수록 같은 창 수라도 결론의 신뢰도가 낮습니다.
- 그래프에는 겹치지 않는 창만 골라 그립니다.
세 가지 모델을 비교합니다.

| 모델 | 설명 |
|---|---|
| `chronos2_covariates` | Chronos-2 + 공변량 (이 코드의 본 모델) |
| `chronos2_univariate` | Chronos-2, 타깃만 사용 → **공변량이 실제로 도움이 되는지** 확인용 |
| `naive_last_value` | 마지막 값을 그대로 유지 → 최소 기준선 (가격류 시계열에서 의외로 강력함) |
| `arima` | auto-ARIMA 기준선 (타깃만 사용) — 아래 설명 참고 |
| `arimax_future_covs` | 미래 공변량을 외생변수로 넣은 ARIMAX (미래 공변량이 있을 때만) |

지표: `MAE`, `RMSE`, `MAPE(%)`, `coverage_80(%)` (실제값이 10~90% 예측구간 안에 든 비율, 80%에 가까울수록 좋음),
`MAE_vs_naive` (naive 대비 MAE 비율, **1보다 작아야 기준선보다 나음**).

> 주의: 백테스트에서 미래 공변량은 해당 구간의 **실제값**을 넣습니다. 실제 운용에서 그 값이 확정된 값이 아니라 *예측치*라면
> 백테스트 성능이 실제보다 좋게 나올 수 있습니다. 미래값이 불확실한 변수는 과거 공변량으로 지정하세요.

### ARIMA 기준선 설정

전통적인 통계 모형과 비교하기 위한 기준선입니다. 백테스트 창마다 **그 시점까지의 데이터만으로** 차수를 다시 고르므로 미래 정보가 새지 않습니다.

| 항목 | 설정 |
|---|---|
| 차분 차수 d | KPSS(귀무=정상)와 ADF(귀무=단위근) 검정, 5% 수준. 1차 차분은 둘 중 하나라도 비정상이면, 2차 차분은 둘 다 비정상일 때만 (`--arima-max-d`, 기본 2) |
| p, q | 0~2 범위에서 AIC 최소 (`--arima-max-pq`) |
| 추세항 | d=0이면 상수, d=1이면 없음/drift 중 AIC로 선택 |
| 학습 길이 | 최근 1000개 관측치 (`--arima-max-train`). ARIMA는 수십 년 데이터를 한 모형으로 맞추면 오히려 나빠지고 느림 |
| 예측구간 | 정규분포 가정 (평균 ± z × 표준오차) → Chronos-2와 같은 분위수(q10/q90)로 비교 |
| 로그 변환 | `--arima-log` (가격처럼 양수이고 변동이 수준에 비례하는 시계열에 권장) |
| 과거 공변량 | ARIMA에는 넣지 않음 (예측 구간의 값을 모르므로). 미래 공변량만 ARIMAX의 외생변수로 사용 |

ARIMA 기준선을 빼려면 `--no-arima`를 붙이세요. 최종 예측 CSV에도 `arima_median`, `arima_q10`, `arima_q90` 컬럼이 추가되고 그래프에 노란 선으로 표시됩니다.

> 백테스트 창이 적으면 최근 국면(예: 급등락기)에 결과가 크게 좌우됩니다. 창 20개로도 5~10% 성능 차이는 통계적으로
> 구분되지 않았습니다. 모델 간 우열이나 설정(컨텍스트 길이 등)을 고를 때는 `--backtest-windows 100` 정도로 늘리고,
> 시간이 오래 걸리면 `--no-arima`를 붙이세요 (ARIMA는 창마다 차수를 다시 탐색합니다).
> 같은 창들로 설정을 고르고 평가까지 하면 결과가 낙관적으로 나오므로, 고를 때 쓰지 않은 기간에서도 확인하세요.

## 6. 출력 파일 (`--output-dir`)

| 파일 | 내용 |
|---|---|
| `forecast_{daily,weekly,monthly}.csv` | 예측 결과: `timestamp`, `median`, `q10`, `q90`, `arima_median`, `arima_q10`, `arima_q90` (+ 사용한 미래 공변량 값). `timestamp`는 `--period-anchor`에 따라 금요일·월말 또는 마지막 날짜 기준 1주·1개월 뒤 |
| `forecast_{...}.png` | 과거값 + 예측 중앙값 + 10~90% 예측구간 그래프 |
| `backtest_metrics.csv` | 주기 × 모델별 백테스트 지표 |
| `backtest_predictions_{...}.csv` | 백테스트 창별 예측값 vs 실제값 |
| `backtest_{...}.png` | 백테스트 그래프 |
| `history_{...}.csv` | 모델에 실제로 들어간 리샘플링된 과거 데이터 (수익률 공변량 `*_logret` 포함, 점검용) |
| `summary.json` | 설정, 주기별 구간 정보(빈도, `period_anchor`), 지표 요약 |

## 7. 주요 옵션

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--data` | (필수) | 일간 데이터 파일 |
| `--target` | (필수) | 예측할 컬럼 |
| `--date-col` | 자동 | 날짜 컬럼 |
| `--sheets` | 전체 | 엑셀에서 읽을 시트 (전체 시트는 날짜 기준 병합) |
| `--past-covariates` | 자동 | 과거 공변량 컬럼들 |
| `--future-covariates` / `--future-data` | 없음 | 미래 공변량 컬럼들 / 그 미래값 파일 |
| `--return-covariates` | 없음 | 로그 수익률로 바꿔 과거 공변량으로 추가할 컬럼들 (`컬럼명_logret`) |
| `--freqs` | `D W M` | 예측할 주기 (일부만 가능, 예: `--freqs W M`) |
| `--horizons` | `D=30 W=12 M=6` | 주기별 예측 스텝 수 |
| `--backtest-windows` | `3` | 백테스트 창 수 (`--no-backtest`로 생략) |
| `--backtest-step` | horizon | 주기별 창 간격 (예: `D=5 W=1`). horizon보다 작으면 창이 겹침 |
| `--daily-freq` | `auto` | `D`(달력일) / `B`(영업일) |
| `--fill-method` | `ffill` | 빠진 날 처리 (`ffill` / `none`) |
| `--period-anchor` | `auto` | 주간·월간 기준: `calendar`(금요일·월말) / `latest`(마지막 날짜 기준 1주·1개월) / `auto` |
| `--keep-incomplete-period` | 꺼짐 | `calendar` 기준에서 미완성 마지막 주/월 유지 (`auto`와 함께 쓰면 `calendar`로 고정) |
| `--quantiles` | `0.1 0.5 0.9` | 예측 분위수 (0.5는 항상 포함) |
| `--model` | `amazon/chronos-2` | `autogluon/chronos-2-small`(28M, 더 빠름) 등 |
| `--device` | `auto` | `cuda` / `cpu` / `mps` |
| `--context-length` | `512` | 모델에 넣는 최대 과거 길이. `0`이면 모델 최대(8192) |
| `--no-arima` | 꺼짐 | ARIMA 기준선 생략 |
| `--arima-max-train` | `1000` | ARIMA 학습 관측치 수 |
| `--arima-max-pq` / `--arima-max-d` | `2` / `2` | auto-ARIMA 탐색 범위 |
| `--arima-log` | 꺼짐 | ARIMA를 로그 변환 후 적합 |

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
    # context_length=512, period_anchor="auto", return_covariates=["fx_rate"],
)
run(cfg)
```
