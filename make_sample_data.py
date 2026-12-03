"""
테스트용 합성(가상) 일간 데이터 생성기.

만들어지는 파일
  data/sample_daily.csv              : 과거 일간 데이터 (영업일, 주말 제외)
      date, target, leading_index, fx_rate, policy_rate
  data/sample_future_covariates.csv  : 미래값을 아는 공변량(policy_rate)의 예측 구간 값
      date, policy_rate

변수 설명 (가상의 관계)
  - leading_index : 타깃을 약 10영업일 선행하는 지표 (과거값만 알 수 있음)
  - fx_rate       : 타깃과 약하게 연동되는 환율 성격의 변수 (과거값만 알 수 있음)
  - policy_rate   : 미리 공표된 일정에 따라 바뀌는 금리 (미래값을 알 수 있음)
  - target        : 예측하려는 시계열 (추세 + 연간 계절성 + 공변량 효과 + 잡음)

실제 데이터를 쓸 때도 이 CSV와 같은 "날짜 1열 + 변수 여러 열" 형식이면 됩니다.
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
START, END = "2019-01-01", "2026-12-03"  # 마지막 날짜가 목요일 → 주/월 마지막 구간이 '미완성'
FUTURE_END = "2027-12-31"


def policy_rate_schedule(dates: pd.DatetimeIndex) -> np.ndarray:
    """공표된 기준금리 일정(가상). 변경일 이후 값이 유지되는 계단 함수."""
    changes = [
        ("2019-01-01", 1.75), ("2019-10-15", 1.25), ("2020-03-16", 0.50),
        ("2021-08-26", 0.75), ("2021-11-25", 1.00), ("2022-04-14", 1.50),
        ("2022-07-13", 2.25), ("2022-10-12", 3.00), ("2023-01-13", 3.50),
        ("2024-10-11", 3.25), ("2024-11-28", 3.00), ("2025-02-25", 2.75),
        ("2025-05-29", 2.50), ("2026-07-16", 2.75), ("2026-10-22", 3.00),
        # ↓ 미래 일정 (예측 시점에 이미 공표되어 있다고 가정)
        ("2027-01-14", 3.25), ("2027-04-15", 3.50), ("2027-08-26", 3.25),
    ]
    s = pd.Series(np.nan, index=dates)
    for d, v in changes:
        s[s.index >= pd.Timestamp(d)] = v
    return s.to_numpy()


def main() -> None:
    rng = np.random.default_rng(SEED)
    all_dates = pd.bdate_range(START, FUTURE_END)  # 영업일(월~금)
    n = len(all_dates)

    # 선행지표: AR(1) 과정
    lead = np.zeros(n)
    for t in range(1, n):
        lead[t] = 0.98 * lead[t - 1] + rng.normal(0, 1.0)

    # 환율: 랜덤워크
    fx = 1200 + np.cumsum(rng.normal(0, 3.0, n))

    rate = policy_rate_schedule(all_dates)

    # 타깃: 추세 + 연간 계절성 + 10영업일 전 선행지표 + 금리 효과 + 환율 효과 + AR 잡음
    t_idx = np.arange(n)
    trend = 100 + 0.02 * t_idx
    season = 6 * np.sin(2 * np.pi * all_dates.dayofyear / 365.25)
    lead_lag = np.concatenate([np.zeros(10), lead[:-10]])
    noise = np.zeros(n)
    for t in range(1, n):
        noise[t] = 0.9 * noise[t - 1] + rng.normal(0, 0.8)
    target = trend + season + 0.8 * lead_lag - 8.0 * rate + 0.02 * (fx - 1200) + noise

    df = pd.DataFrame(
        {
            "date": all_dates,
            "target": target.round(3),
            "leading_index": lead.round(3),
            "fx_rate": fx.round(2),
            "policy_rate": rate,
        }
    )

    out_dir = Path(__file__).resolve().parent / "data"
    out_dir.mkdir(exist_ok=True)

    hist = df[df["date"] <= END]
    future = df.loc[df["date"] > END, ["date", "policy_rate"]]

    hist.to_csv(out_dir / "sample_daily.csv", index=False)
    future.to_csv(out_dir / "sample_future_covariates.csv", index=False)
    print(f"과거 데이터 : {out_dir / 'sample_daily.csv'}  ({len(hist)}행, {hist.date.min().date()} ~ {hist.date.max().date()})")
    print(f"미래 공변량 : {out_dir / 'sample_future_covariates.csv'}  ({len(future)}행, ~ {future.date.max().date()})")


if __name__ == "__main__":
    main()
