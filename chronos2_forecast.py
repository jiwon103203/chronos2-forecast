#!/usr/bin/env python
"""
Chronos-2 공변량 기반 시계열 예측 (일간 / 주간 / 월간)

일간 데이터 파일 하나를 받아
  1) 일간(그대로) / 주간 / 월간으로 리샘플링하고 (집계 방식: 기간의 마지막 값, last)
  2) 타깃 시계열 + 다른 시계열 변수(공변량)를 Chronos-2에 넣어 미래를 예측하며
  3) 최근 구간을 떼어 내 백테스트(정확도 평가)를 수행하고
  4) 예측 결과 CSV와 그래프 PNG를 저장합니다.

공변량은 두 종류를 지원합니다.
  - 과거 공변량(past-only)       : 과거값만 알 수 있는 변수 (예: 다른 종목 주가, 환율)
  - 미래 공변량(known future)    : 예측 구간의 값도 미리 알고 있는 변수 (예: 공표된 금리 일정, 휴일, 계획된 행사)
    → 예측 구간의 값을 별도 파일(--future-data)로 제공해야 합니다.

사용 예
  python chronos2_forecast.py \
      --data data/sample_daily.csv --date-col date --target target \
      --past-covariates leading_index fx_rate \
      --future-covariates policy_rate --future-data data/sample_future_covariates.csv \
      --horizons D=30 W=12 M=6 --output-dir outputs

주간·월간은 기본적으로(--period-anchor auto) 마지막 주/월이 끝나지 않았으면 마지막 데이터 날짜를 기준으로
1주 / 1개월 간격으로 나눠, 주 중간·월 중간에 실행해도 최신 일간 데이터가 반영되도록 합니다.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ID_COL = "item_id"
TS_COL = "timestamp"
FREQ_NAMES = {"D": "daily", "W": "weekly", "M": "monthly"}
FREQ_KO = {"D": "일간", "W": "주간", "M": "월간"}
DEFAULT_HORIZONS = {"D": 30, "W": 12, "M": 6}
# 그래프에 보여줄 과거 구간 길이(최소값)
HISTORY_POINTS = {"D": 120, "W": 52, "M": 36}
# --return-covariates로 만드는 로그 수익률 컬럼 이름의 접미사 (예: sox → sox_logret)
RET_SUFFIX = "_logret"
WEEKDAY_ABBR = ["MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"]
DEFAULT_CONTEXT_LENGTH = 512

# 그래프 색상 (categorical 고정 순서)
C_ACTUAL = "#257de0"  # 실제값 / 과거값
C_COV = "#f47230"  # Chronos-2 + 공변량
C_UNI = "#00b894"  # Chronos-2 단변량
C_ARIMA = "#f2a600"  # ARIMA 기준선
C_GRID = "#e6e6e6"
C_MUTED = "#8a8a8a"
C_TEXT = "#191919"


# --------------------------------------------------------------------------------------
# 설정
# --------------------------------------------------------------------------------------
@dataclass
class Config:
    data_path: Path
    target: str
    date_col: str = "auto"  # auto → date/Date 컬럼 또는 첫 번째 날짜형 컬럼
    sheets: list[str] | None = None  # 엑셀 시트 선택 (None → 전체 시트 병합)
    past_covariates: list[str] | None = None  # None → 자동(나머지 숫자형 컬럼 전부)
    future_covariates: list[str] = field(default_factory=list)
    future_data_path: Path | None = None
    # 로그 수익률(log(x_t / x_t-1))로 바꿔 과거 공변량으로 추가할 컬럼 (원래 컬럼은 과거 공변량에 있을 때만 함께 들어감)
    return_covariates: list[str] = field(default_factory=list)
    freqs: list[str] = field(default_factory=lambda: ["D", "W", "M"])
    horizons: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_HORIZONS))
    backtest_windows: int = 3
    # 백테스트 창 사이 간격(스텝 수) — 주기별. 없으면 horizon과 같음(창이 겹치지 않음).
    # horizon보다 작게 주면 창이 겹치지만, 예측 기간이 달라도 같은 평가 구간·같은 시작 시점으로 비교할 수 있음
    backtest_step: dict[str, int] = field(default_factory=dict)
    daily_freq: str = "auto"  # auto | D (달력일) | B (영업일)
    fill_method: str = "ffill"  # ffill | none
    keep_incomplete_period: bool = False
    # 주간·월간 기간 나누는 기준: auto | calendar(금요일 마감 주, 월말) | latest(마지막 데이터 날짜 기준 1주/1개월 간격)
    period_anchor: str = "auto"
    quantiles: list[float] = field(default_factory=lambda: [0.1, 0.5, 0.9])
    model_id: str = "amazon/chronos-2"
    device: str = "auto"
    # Chronos-2에 넣는 최대 과거 길이 (None이면 모델 최대 8192).
    # 지수처럼 수준이 장기 평균에서 크게 벗어난 시계열은 긴 컨텍스트에서 예측이 과거 수준 쪽으로 끌려가므로 512를 기본으로 둠
    context_length: int | None = DEFAULT_CONTEXT_LENGTH
    output_dir: Path = Path("outputs")
    # ARIMA 기준선
    arima: bool = True
    arima_max_train: int = 1000  # ARIMA 학습에 쓰는 최근 관측치 수 (Chronos-2와 달리 긴 과거가 오히려 해가 되고 느림)
    arima_max_pq: int = 2  # p, q 탐색 범위 0..N (AIC 기준 선택)
    arima_max_d: int = 2  # 차분 차수 상한 (1로 두면 가격 시계열에서 추세 과잉 외삽 방지)
    arima_log: bool = False  # 로그 변환 후 적합 (가격처럼 양수·비율 변동인 시계열에 유용)


@dataclass
class FreqData:
    key: str  # D / W / M
    rule: str | pd.DateOffset  # pandas 빈도 (B, D, W-FRI, ME, W-THU, DateOffset(months=1) ...)
    horizon: int
    history: pd.DataFrame  # index=timestamp, columns=[target, *covariates]
    future_known: pd.DataFrame | None  # index=예측 시점, columns=미래 공변량
    dropped_period: pd.Timestamp | None  # 미완성이라 제외한 마지막 구간
    anchor: str = "calendar"  # calendar | latest (주간·월간 기간을 나눈 기준)
    label: str = ""  # 화면·summary.json에 보여줄 빈도 설명

    @property
    def name(self) -> str:
        return FREQ_NAMES[self.key]


# --------------------------------------------------------------------------------------
# 데이터 읽기 / 정리
# --------------------------------------------------------------------------------------
def read_tables(path: Path, sheets: list[str] | None = None) -> list[tuple[str, pd.DataFrame]]:
    """파일을 (이름, DataFrame) 목록으로 읽기. 엑셀은 시트별로 따로 읽습니다."""
    suffix = path.suffix.lower()
    if suffix in (".csv", ".txt"):
        return [(path.stem, pd.read_csv(path))]
    if suffix in (".xlsx", ".xls"):
        book = pd.read_excel(path, sheet_name=None)  # openpyxl 필요
        if sheets:
            missing = [s for s in sheets if s not in book]
            if missing:
                raise ValueError(f"'{path.name}'에 시트가 없습니다: {missing} (시트 목록: {list(book)})")
            book = {s: book[s] for s in sheets}
        return [(name, df) for name, df in book.items() if not df.dropna(how="all").empty]
    if suffix == ".parquet":
        return [(path.stem, pd.read_parquet(path))]
    raise ValueError(f"지원하지 않는 파일 형식입니다: {path} (csv / xlsx / parquet 지원)")


def _find_date_col(df: pd.DataFrame, date_col: str, where: str) -> str:
    if date_col != "auto":
        if date_col not in df.columns:
            raise ValueError(f"{where}에 날짜 컬럼 '{date_col}'이 없습니다. 컬럼 목록: {list(df.columns)}")
        return date_col
    for c in df.columns:  # 'date' / 'Date' / 'DATE' ...
        if str(c).strip().lower() in ("date", "datetime", "timestamp", "날짜", "일자"):
            return c
    first = df.columns[0]
    if pd.to_datetime(df[first], errors="coerce").notna().mean() > 0.9:
        return first
    raise ValueError(f"{where}에서 날짜 컬럼을 찾지 못했습니다. --date-col로 지정해주세요. 컬럼 목록: {list(df.columns)}")


def load_daily(path: Path, date_col: str = "auto", sheets: list[str] | None = None) -> pd.DataFrame:
    """일간 데이터 로드. 엑셀에 시트가 여러 개면 (시트마다 날짜+변수) 날짜 기준으로 모두 병합합니다.
    변수마다 거래일 달력(한국/미국 휴일)이 달라도 합집합 날짜로 병합되고, 빈 칸은 이후 직전값으로 채웁니다."""
    frames = []
    for name, raw in read_tables(path, sheets):
        dcol = _find_date_col(raw, date_col, f"'{path.name}' [{name}]")
        df = raw.copy()
        df[dcol] = pd.to_datetime(df[dcol], errors="coerce").dt.normalize()
        df = df.dropna(subset=[dcol]).sort_values(dcol).drop_duplicates(subset=dcol, keep="last")
        df = df.set_index(dcol)
        df.index.name = TS_COL
        df.columns = [str(c).strip() for c in df.columns]
        df = df.loc[:, [not c.startswith("Unnamed") for c in df.columns]]  # 엑셀의 빈 열 제거
        frames.append((name, df))

    if len(frames) == 1:
        return frames[0][1]
    # 시트 간 컬럼 이름이 겹치면 '시트명.컬럼명'으로 구분
    seen: dict[str, int] = {}
    for _, df in frames:
        for c in df.columns:
            seen[c] = seen.get(c, 0) + 1
    merged = []
    for name, df in frames:
        merged.append(df.rename(columns={c: f"{name}.{c}" for c in df.columns if seen[c] > 1}))
    return pd.concat(merged, axis=1, join="outer", sort=True)


def detect_daily_freq(index: pd.DatetimeIndex) -> str:
    """최근 약 2년(500행) 기준으로 주말 데이터가 거의 없으면 영업일(B), 아니면 달력일(D).
    (예: 1998년 이전 한국 증시의 토요일 거래처럼 과거에만 있던 주말 데이터에 흔들리지 않도록)"""
    recent = index[-500:]
    weekend_share = float((recent.dayofweek >= 5).mean())
    return "B" if weekend_share < 0.02 else "D"


def column_report(raw: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """변수별 데이터 기간 / 원래 주기 요약 (주기가 다른 변수, 늦게 시작하는 변수 점검용)."""
    rows = []
    for c in cols:
        s = raw[c].dropna()
        gap = s.index.to_series().diff().dt.days.median() if len(s) > 1 else np.nan
        native = "일간" if gap <= 4 else "주간" if gap <= 8 else "월간" if gap <= 35 else "분기" if gap <= 100 else "그 이상"
        rows.append({"column": c, "start": s.index.min().date(), "end": s.index.max().date(),
                     "n": len(s), "주기(추정)": native})
    return pd.DataFrame(rows)


def month_end_alias() -> str:
    try:
        pd.tseries.frequencies.to_offset("ME")  # pandas >= 2.2
        return "ME"
    except ValueError:
        return "M"


def period_rule(key: str, daily_freq: str) -> str:
    if key == "D":
        return daily_freq
    if key == "W":
        # 영업일 데이터면 금요일 마감, 달력일 데이터면 일요일 마감 주
        return "W-FRI" if daily_freq == "B" else "W-SUN"
    if key == "M":
        return month_end_alias()
    raise ValueError(f"알 수 없는 빈도: {key}")


def regularize_daily(df: pd.DataFrame, daily_freq: str, fill_method: str) -> pd.DataFrame:
    """빈틈 없는 일간 인덱스로 맞추기 (Chronos-2는 규칙적인 타임스탬프가 필요).
    영업일(B) 기준이면 휴일 등 빠진 날을 직전 값으로 채웁니다(ffill)."""
    full_index = pd.date_range(df.index[0], df.index[-1], freq=daily_freq)
    out = df.reindex(full_index)
    if fill_method == "ffill":
        out = out.ffill()
    out.index.name = TS_COL
    return out


def resample_last(df: pd.DataFrame, rule: str, fill_method: str) -> pd.DataFrame:
    out = df.resample(rule).last()
    if fill_method == "ffill":
        out = out.ffill()
    out.index.name = TS_COL
    return out


def last_daily_step_in_period(label: pd.Timestamp, daily_freq: str) -> pd.Timestamp:
    """기간 라벨(예: 월말일)에 해당하는 마지막 일간 시점 (영업일이면 마지막 영업일)."""
    return pd.date_range(end=label, periods=1, freq=daily_freq)[0]


def anchor_timestamps(last_ts: pd.Timestamp, key: str, start: pd.Timestamp) -> pd.DatetimeIndex:
    """마지막 날짜에서 1주 / 1개월씩 거슬러 올라간 기준 시점들 (start 이후만).
    월간은 pandas DateOffset(months=k)를 써서 31일처럼 없는 날짜는 그 달 말일로 맞춥니다."""
    unit = "weeks" if key == "W" else "months"
    stamps, k = [], 0
    while (ts := last_ts - pd.DateOffset(**{unit: k})) >= start:
        stamps.append(ts)
        k += 1
    return pd.DatetimeIndex(stamps[::-1])


def latest_anchor_rule(last_ts: pd.Timestamp, key: str) -> tuple[str | pd.DateOffset, str]:
    """마지막 날짜 기준 기간의 pandas 빈도와 설명. 주간은 그 요일로 끝나는 주(W-THU 등), 월간은 매월 같은 날짜."""
    if key == "W":
        rule = f"W-{WEEKDAY_ABBR[last_ts.dayofweek]}"
        return rule, rule
    return pd.DateOffset(months=1), f"매월 {last_ts.day}일"


def sample_asof(df: pd.DataFrame, stamps: pd.DatetimeIndex) -> pd.DataFrame:
    """각 시점에 대해 그 날짜(포함) 이전의 마지막 행을 가져옵니다 (휴일·주말이면 직전 거래일 값)."""
    pos = df.index.searchsorted(stamps, side="right") - 1
    if (pos < 0).any():
        raise ValueError(f"데이터 시작({df.index[0].date()}) 이전 시점은 만들 수 없습니다.")
    out = df.iloc[pos].copy()
    out.index = pd.DatetimeIndex(stamps, name=TS_COL)
    return out


def add_return_columns(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """지정한 컬럼의 로그 수익률 컬럼(접미사 _logret)을 추가. 주간·월간은 기간 간 수익률이 됩니다."""
    if not cols:
        return df
    out = df.copy()
    for c in cols:
        out[f"{c}{RET_SUFFIX}"] = np.log(out[c].astype(float)).diff()
    return out


def future_timestamps(last_ts: pd.Timestamp, rule: str | pd.DateOffset, horizon: int) -> pd.DatetimeIndex:
    """Chronos-2가 내부적으로 만드는 예측 시점과 동일한 방식으로 생성."""
    offset = pd.tseries.frequencies.to_offset(rule)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=pd.errors.PerformanceWarning)
        return pd.DatetimeIndex([last_ts + k * offset for k in range(1, horizon + 1)])


# --------------------------------------------------------------------------------------
# 입력 준비
# --------------------------------------------------------------------------------------
def resolve_columns(cfg: Config, raw: pd.DataFrame) -> tuple[list[str], list[str]]:
    cols = list(raw.columns)
    if cfg.target not in cols:
        raise ValueError(f"타깃 컬럼 '{cfg.target}'이 없습니다. 컬럼 목록: {cols}")
    if not pd.api.types.is_numeric_dtype(raw[cfg.target]):
        raise ValueError(f"타깃 컬럼 '{cfg.target}'은 숫자형이어야 합니다 (현재 {raw[cfg.target].dtype}).")

    future_covs = list(cfg.future_covariates)
    if cfg.past_covariates is None:
        # 자동: 타깃·미래 공변량을 제외한 숫자형 컬럼 전부를 과거 공변량으로 사용
        past_covs = [
            c for c in cols if c not in [cfg.target, *future_covs] and pd.api.types.is_numeric_dtype(raw[c])
        ]
    else:
        past_covs = list(cfg.past_covariates)

    for c in past_covs + future_covs:
        if c not in cols:
            raise ValueError(f"공변량 컬럼 '{c}'이 데이터에 없습니다. 컬럼 목록: {cols}")
        if c == cfg.target:
            raise ValueError(f"'{c}'는 타깃이므로 공변량으로 지정할 수 없습니다.")
        if c in (ID_COL, TS_COL):
            raise ValueError(f"컬럼 이름 '{c}'는 내부 예약어와 겹칩니다. 이름을 바꿔주세요.")
    both = set(past_covs) & set(future_covs)
    if both:
        raise ValueError(f"과거 공변량과 미래 공변량에 동시에 지정된 컬럼이 있습니다: {sorted(both)}")
    if future_covs and cfg.future_data_path is None:
        raise ValueError(
            "미래 공변량(--future-covariates)을 쓰려면 예측 구간의 값이 담긴 파일(--future-data)이 필요합니다."
        )
    return past_covs, future_covs


def resolve_return_covariates(cfg: Config, raw: pd.DataFrame, future_covs: list[str]) -> list[str]:
    """--return-covariates 검증. Chronos-2에 과거 공변량으로 들어갈 로그 수익률 컬럼 이름 목록을 돌려줍니다."""
    names = []
    for c in dict.fromkeys(cfg.return_covariates):
        if c not in raw.columns:
            raise ValueError(f"수익률 공변량 컬럼 '{c}'이 데이터에 없습니다. 컬럼 목록: {list(raw.columns)}")
        if c == cfg.target:
            raise ValueError(f"'{c}'는 타깃이므로 수익률 공변량으로 지정할 수 없습니다.")
        if c in future_covs:
            raise ValueError(f"'{c}'는 미래 공변량이므로 수익률 공변량으로 지정할 수 없습니다.")
        if not pd.api.types.is_numeric_dtype(raw[c]):
            raise ValueError(f"수익률 공변량 '{c}'은 숫자형이어야 합니다 (현재 {raw[c].dtype}).")
        if (raw[c].dropna() <= 0).any():
            raise ValueError(f"수익률 공변량 '{c}'에 0 이하 값이 있어 로그 수익률을 계산할 수 없습니다.")
        name = f"{c}{RET_SUFFIX}"
        if name in raw.columns:
            raise ValueError(f"'{name}' 컬럼이 이미 데이터에 있어 수익률 공변량 이름과 겹칩니다.")
        names.append(name)
    return names


def build_future_daily(
    cfg: Config, hist_daily: pd.DataFrame, future_covs: list[str], daily_freq: str
) -> pd.DataFrame | None:
    """과거 구간 값 + 미래 파일 값을 이어 붙인 '미래 공변량'의 일간 시계열."""
    if not future_covs:
        return None
    fut = load_daily(cfg.future_data_path, cfg.date_col)
    missing = [c for c in future_covs if c not in fut.columns]
    if missing:
        raise ValueError(f"미래 공변량 파일에 컬럼이 없습니다: {missing}")
    last_hist = hist_daily.index[-1]
    fut = fut.loc[fut.index > last_hist, future_covs]  # 겹치는 날짜는 과거 데이터 우선
    if fut.empty:
        raise ValueError(f"미래 공변량 파일에 과거 데이터 마지막 날짜({last_hist.date()}) 이후의 값이 없습니다.")
    combined = pd.concat([hist_daily[future_covs], fut])
    full_index = pd.date_range(combined.index[0], combined.index[-1], freq=daily_freq)
    combined = combined.reindex(full_index).ffill()
    combined.index.name = TS_COL
    return combined


def build_freq_data(
    key: str,
    cfg: Config,
    daily: pd.DataFrame,
    future_daily: pd.DataFrame | None,
    future_covs: list[str],
    daily_freq: str,
    model_cols: list[str],
) -> FreqData:
    """주기별 입력 만들기. model_cols = Chronos-2에 넣을 공변량 (과거 + 수익률 + 미래 공변량).

    주간·월간 기간 나누기 (cfg.period_anchor)
      - calendar: 금요일(달력일 데이터면 일요일) 마감 주 / 월말. 아직 끝나지 않은 마지막 주·월은 제외
      - latest  : 마지막 데이터 날짜에서 1주 / 1개월씩 거슬러 올라간 시점 (목요일에 끝나면 매주 목요일, 3일이면 매월 3일)
      - auto    : 마지막 주·월이 끝났으면 calendar, 아니면 latest → 주 중간·월 중간에 실행해도 최신 데이터 반영
    """
    horizon = int(cfg.horizons[key])
    dropped, anchor = None, "calendar"
    if key == "D":
        rule = label = daily_freq
        hist = daily.copy()
    else:
        rule = label = period_rule(key, daily_freq)
        hist = resample_last(daily, rule, cfg.fill_method)
        last_label = hist.index[-1]
        complete = daily.index[-1] >= last_daily_step_in_period(last_label, daily_freq)
        use_latest = cfg.period_anchor == "latest" or (
            cfg.period_anchor == "auto" and not complete and not cfg.keep_incomplete_period
        )
        if use_latest:
            anchor = "latest"
            last_ts = daily.index[-1]
            rule, label = latest_anchor_rule(last_ts, key)
            hist = sample_asof(daily, anchor_timestamps(last_ts, key, daily.index[0]))
        elif not complete and not cfg.keep_incomplete_period:
            # 마지막 주/월이 아직 끝나지 않았으면 그 구간의 'last' 값은 기간 말 값이 아니므로 제외
            dropped = last_label
            hist = hist.iloc[:-1]

    hist = add_return_columns(hist, cfg.return_covariates)[[cfg.target, *model_cols]]

    future_known = None
    if future_covs:
        fts = future_timestamps(hist.index[-1], rule, horizon)
        need_until = last_daily_step_in_period(fts[-1], daily_freq)
        if future_daily.index[-1] < need_until:
            raise ValueError(
                f"[{FREQ_KO[key]}] 미래 공변량 값이 {need_until.date()}까지 필요하지만 "
                f"{future_daily.index[-1].date()}까지만 있습니다. 미래 공변량 파일을 늘리거나 horizon을 줄여주세요."
            )
        if key == "D":
            future_known = future_daily.reindex(fts)
        elif anchor == "latest":
            future_known = sample_asof(future_daily, fts)
        else:
            future_known = resample_last(future_daily, rule, cfg.fill_method).reindex(fts)
        future_known.index.name = TS_COL

    return FreqData(key, rule, horizon, hist, future_known, dropped, anchor, label)


# --------------------------------------------------------------------------------------
# Chronos-2
# --------------------------------------------------------------------------------------
def load_pipeline(model_id: str, device: str):
    import torch
    from chronos import Chronos2Pipeline

    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    print(f"\n▶ 모델 로드: {model_id} (device={device})")
    return Chronos2Pipeline.from_pretrained(model_id, device_map=device)


def to_long(df: pd.DataFrame, item_id: str) -> pd.DataFrame:
    out = df.reset_index()
    out.insert(0, ID_COL, item_id)
    return out


def chronos_predict(
    pipe, context: pd.DataFrame, future_df: pd.DataFrame | None, fd: FreqData, cfg: Config
) -> pd.DataFrame:
    """context: [item_id, timestamp, target, (공변량...)] long 형식.
    context 안의 공변량 중 future_df에도 있는 컬럼은 '미래 공변량', 나머지는 '과거 공변량'으로 처리됩니다."""
    return pipe.predict_df(
        context,
        future_df=future_df,
        id_column=ID_COL,
        timestamp_column=TS_COL,
        target=cfg.target,
        prediction_length=fd.horizon,
        quantile_levels=cfg.quantiles,
        freq=fd.rule,
        context_length=cfg.context_length,
    )


def q_col(q: float) -> str:
    """Chronos-2 predict_df 결과의 분위수 컬럼명 (예: '0.1')"""
    return str(q)


def q_name(q: float) -> str:
    """저장용 분위수 컬럼명 (예: 0.1 → 'q10', 0.05 → 'q5')"""
    return f"q{q * 100:g}"


# --------------------------------------------------------------------------------------
# 백테스트
# --------------------------------------------------------------------------------------
def _quiet(func):
    """statsmodels의 수렴/빈도 경고를 숨김 (결과에는 영향 없음)."""
    import functools

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return func(*args, **kwargs)
    return wrapper


@dataclass
class ArimaResult:
    order: tuple[int, int, int]
    trend: str
    quantiles: dict[float, np.ndarray]  # 분위수 → 예측값 (정규분포 가정 예측구간)


def _select_d(y: np.ndarray, max_d: int = 2) -> int:
    """차분 차수 결정 (5% 수준, 최대 2). 검정: KPSS(귀무=정상), ADF(귀무=단위근).
    - 1차 차분: 둘 중 하나라도 비정상을 가리키면 차분 → 가격 수준을 정상으로 오판하는 것을 방지
    - 2차 차분: 둘 다 비정상을 가리킬 때만 → 급등락 구간에서의 과대 차분(추세 과잉 외삽) 방지"""
    from statsmodels.tsa.stattools import adfuller, kpss

    d, series = 0, y[~np.isnan(y)]
    while d < max_d:
        try:
            kpss_p = kpss(series, regression="c", nlags="auto")[1]
            adf_p = adfuller(series, autolag="AIC")[1]
        except Exception:
            break
        nonstationary = [kpss_p < 0.05, adf_p >= 0.05]
        if not (any(nonstationary) if d == 0 else all(nonstationary)):
            break
        series, d = np.diff(series), d + 1
    return d


@_quiet
def select_arima_order(y: np.ndarray, cfg: Config) -> tuple[tuple[int, int, int], str]:
    """auto-ARIMA (비계절): d는 KPSS+ADF 검정, (p, q)와 추세항은 AIC 최소로 선택."""
    from statsmodels.tsa.arima.model import ARIMA

    d = _select_d(y, cfg.arima_max_d)
    trends = {0: ["c"], 1: ["n", "t"], 2: ["n"]}[d]  # d=1의 't'는 drift(평균 증가율)
    best, best_aic = ((1, d, 0), trends[0]), np.inf
    for p in range(cfg.arima_max_pq + 1):
        for q in range(cfg.arima_max_pq + 1):
            for trend in trends:
                try:
                    res = ARIMA(y, order=(p, d, q), trend=trend).fit()
                except Exception:
                    continue
                if np.isfinite(res.aic) and res.aic < best_aic:
                    best, best_aic = ((p, d, q), trend), res.aic
    return best


@_quiet
def arima_forecast(
    y: pd.Series,
    horizon: int,
    cfg: Config,
    exog: pd.DataFrame | None = None,
    exog_future: pd.DataFrame | None = None,
    order: tuple[tuple[int, int, int], str] | None = None,
) -> ArimaResult:
    """ARIMA(또는 미래 공변량을 외생변수로 쓰는 ARIMAX) 예측.
    - 최근 arima_max_train개 관측치만 사용
    - order를 주지 않으면 auto-ARIMA로 선택 (ARIMAX는 같은 차수를 재사용)
    - 분위수는 정규분포 가정: mean + z_q * se"""
    from scipy.stats import norm
    from statsmodels.tsa.arima.model import ARIMA

    y = y.iloc[-cfg.arima_max_train :].astype(float)
    if cfg.arima_log:
        if (y <= 0).any():
            raise ValueError("--arima-log는 타깃이 모두 양수일 때만 쓸 수 있습니다.")
        y = np.log(y)
    values = y.to_numpy()
    if order is None:
        order = select_arima_order(values, cfg)
    (p, d, q), trend = order

    ex = exf = None
    if exog is not None:
        ex = exog.iloc[-cfg.arima_max_train :].astype(float).ffill().bfill().to_numpy()
        exf = exog_future.astype(float).ffill().bfill().to_numpy()
    try:
        res = ARIMA(values, exog=ex, order=(p, d, q), trend=trend).fit()
    except Exception:  # 수렴 실패 시 단순 모형으로 대체
        (p, d, q), trend = (0, 1, 0), "n"
        res = ARIMA(values, exog=ex, order=(p, d, q), trend=trend).fit()
    fc = res.get_forecast(horizon, exog=exf)
    mean, se = np.asarray(fc.predicted_mean), np.asarray(fc.se_mean)
    qs = {}
    for qlev in cfg.quantiles:
        v = mean + norm.ppf(qlev) * se
        qs[qlev] = np.exp(v) if cfg.arima_log else v
    return ArimaResult((p, d, q), trend, qs)


def compute_metrics(df: pd.DataFrame, q_lo: float | None, q_hi: float | None) -> dict:
    y, p = df["actual"].to_numpy(float), df["median"].to_numpy(float)
    err = p - y
    nz = np.abs(y) > 1e-12
    out = {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAPE(%)": float(np.mean(np.abs(err[nz]) / np.abs(y[nz])) * 100) if nz.any() else np.nan,
    }
    if q_lo is not None and q_hi is not None and "q_lo" in df and df["q_lo"].notna().all():
        inside = (y >= df["q_lo"].to_numpy(float)) & (y <= df["q_hi"].to_numpy(float))
        out[f"coverage_{int(round((q_hi - q_lo) * 100))}(%)"] = float(inside.mean() * 100)
    out["n_points"] = int(len(df))
    return out


def backtest_step(cfg: Config, fd: FreqData) -> int:
    """백테스트 창 간격 (지정하지 않으면 horizon → 창이 겹치지 않음)."""
    step = int(cfg.backtest_step.get(fd.key, fd.horizon))
    if step < 1:
        raise ValueError(f"[{FREQ_KO[fd.key]}] 백테스트 간격은 1 이상이어야 합니다 (현재 {step}).")
    return step


def run_backtest(
    pipe, fd: FreqData, cfg: Config, covariate_cols: list[str], future_covs: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """최근 구간을 n개 창으로 떼어 내 예측 → 실제값과 비교 (rolling-origin).
    마지막 창은 데이터 끝에서 끝나고, 그 앞의 창들은 step(기본 = horizon, 겹치지 않음)씩 앞에서 시작합니다.
    모든 창을 item_id로 구분해 한 번의 호출로 일괄 예측합니다."""
    hist, h = fd.history, fd.horizon
    step = backtest_step(cfg, fd)
    n = len(hist)
    min_context = max(2 * h, 10)
    cutoffs = [c for j in range(cfg.backtest_windows - 1, -1, -1) if (c := n - h - j * step) >= min_context]
    if cutoffs and step != h:
        span = f"{hist.index[cutoffs[0] - 1].date()} ~ {hist.index[cutoffs[-1] - 1].date()}"
        overlap = "창끼리 겹침" if step < h else "창 사이에 빈 구간 있음"
        print(f"  [{FREQ_KO[fd.key]}] 백테스트 창 {len(cutoffs)}개, {step}스텝 간격 (h={h}, {overlap}), 시작 시점 {span}")
    if not cutoffs:
        print(f"  ! [{FREQ_KO[fd.key]}] 데이터가 짧아 백테스트를 건너뜁니다 (필요: {min_context + h}개 이상, 현재 {n}개).")
        return pd.DataFrame(), pd.DataFrame()
    if len(cutoffs) < cfg.backtest_windows:
        print(f"  ! [{FREQ_KO[fd.key]}] 데이터 길이 때문에 백테스트 창을 {len(cutoffs)}개만 사용합니다.")

    uni_ctx, cov_ctx, cov_fut, actual_rows, naive_rows, arima_rows = [], [], [], [], [], []
    q_lo, q_hi = min(cfg.quantiles), max(cfg.quantiles)
    q_lo, q_hi = (q_lo, q_hi) if q_lo < 0.5 < q_hi else (None, None)
    for w, cut in enumerate(cutoffs, start=1):
        wid = f"w{w}"
        ctx, act = hist.iloc[:cut], hist.iloc[cut : cut + h]
        uni_ctx.append(to_long(ctx[[cfg.target]], wid))
        if covariate_cols:
            cov_ctx.append(to_long(ctx[[cfg.target, *covariate_cols]], wid))
            if future_covs:
                # 미래 공변량은 실제로 '알고 있는' 값이므로 해당 구간의 실제값을 그대로 사용
                cov_fut.append(to_long(act[future_covs], wid))
        a = act[[cfg.target]].rename(columns={cfg.target: "actual"}).reset_index()
        a.insert(0, ID_COL, wid)
        a["cutoff"] = ctx.index[-1]
        actual_rows.append(a)
        naive_rows.append(
            pd.DataFrame({ID_COL: wid, TS_COL: act.index, "median": ctx[cfg.target].iloc[-1]})
        )
        if cfg.arima:
            # ARIMA: 타깃만 사용 (차수는 창마다 해당 시점까지의 데이터로 다시 선택 → 미래 정보 누수 없음)
            ar = arima_forecast(ctx[cfg.target], h, cfg)
            arima_rows.append(_arima_frame(ar, wid, act.index, "arima", q_lo, q_hi))
            msg = f"    {wid} ARIMA{ar.order} trend={ar.trend}"
            if future_covs:
                # ARIMAX: 미래 공변량을 외생변수로 사용 (같은 차수 재사용)
                arx = arima_forecast(ctx[cfg.target], h, cfg, exog=ctx[future_covs], exog_future=act[future_covs],
                                     order=(ar.order, ar.trend))
                arima_rows.append(_arima_frame(arx, wid, act.index, "arimax_future_covs", q_lo, q_hi))
                msg += " (+ARIMAX)"
            print(msg)

    def tidy(pred: pd.DataFrame, model: str) -> pd.DataFrame:
        out = pred[[ID_COL, TS_COL]].copy()
        out["median"] = pred[q_col(0.5)].to_numpy()
        out["q_lo"] = pred[q_col(q_lo)].to_numpy() if q_lo is not None else np.nan
        out["q_hi"] = pred[q_col(q_hi)].to_numpy() if q_hi is not None else np.nan
        out["model"] = model
        return out

    preds = [tidy(chronos_predict(pipe, pd.concat(uni_ctx), None, fd, cfg), "chronos2_univariate")]
    if covariate_cols:
        fut_df = pd.concat(cov_fut) if cov_fut else None
        preds.append(tidy(chronos_predict(pipe, pd.concat(cov_ctx), fut_df, fd, cfg), "chronos2_covariates"))
    naive = pd.concat(naive_rows)
    naive["q_lo"], naive["q_hi"], naive["model"] = np.nan, np.nan, "naive_last_value"
    preds.append(naive)
    preds.extend(arima_rows)

    actual = pd.concat(actual_rows)
    bt = pd.concat(preds).merge(actual, on=[ID_COL, TS_COL], how="inner")
    bt = bt.rename(columns={ID_COL: "window"})
    bt.insert(0, "freq", fd.name)
    # 예측 스텝 (1 = 시작 시점 다음 첫 시점): 예측 기간별 오차를 보려면 이 열로 묶으면 됨
    bt["step"] = hist.index.get_indexer(bt[TS_COL]) - hist.index.get_indexer(bt["cutoff"])

    rows = []
    for model, g in bt.groupby("model", sort=False):
        rows.append({"freq": fd.name, "model": model, "n_windows": len(cutoffs), **compute_metrics(g, q_lo, q_hi)})
    metrics = pd.DataFrame(rows)
    naive_mae = metrics.loc[metrics["model"] == "naive_last_value", "MAE"]
    if len(naive_mae) and naive_mae.iloc[0] > 0:
        metrics["MAE_vs_naive"] = metrics["MAE"] / naive_mae.iloc[0]
    return metrics, bt


def _arima_frame(ar: ArimaResult, wid: str, index: pd.DatetimeIndex, model: str, q_lo, q_hi) -> pd.DataFrame:
    return pd.DataFrame({
        ID_COL: wid, TS_COL: index, "median": ar.quantiles[0.5],
        "q_lo": ar.quantiles[q_lo] if q_lo is not None else np.nan,
        "q_hi": ar.quantiles[q_hi] if q_hi is not None else np.nan,
        "model": model,
    })


# --------------------------------------------------------------------------------------
# 그래프
# --------------------------------------------------------------------------------------
def _style_axes(ax, title: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, color=C_TEXT)
    ax.set_ylabel(ylabel, color=C_TEXT)
    ax.grid(True, color=C_GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(C_GRID)
    ax.tick_params(colors=C_MUTED)
    ax.legend(frameon=False, loc="upper left", fontsize=9)


def _interval(ax, x, lo, hi, color: str, alpha: float, width: float, label: str | None = None) -> None:
    """예측구간 그리기. 시점이 하나뿐이면(h=1) fill_between이 보이지 않으므로 세로 막대로 그립니다."""
    x = pd.DatetimeIndex(x)
    if len(x) > 1:
        ax.fill_between(x, lo, hi, color=color, alpha=alpha, lw=0, label=label)
    else:
        ax.vlines(x, np.asarray(lo, float), np.asarray(hi, float), colors=color, alpha=min(1.0, alpha * 2),
                  lw=width, label=label)


def plot_forecast(fd: FreqData, forecast: pd.DataFrame, cfg: Config, path: Path, q_lo, q_hi) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_hist = min(len(fd.history), max(5 * fd.horizon, HISTORY_POINTS[fd.key]))
    hist = fd.history[cfg.target].iloc[-n_hist:]
    fig, ax = plt.subplots(figsize=(12, 4.2), dpi=150)
    ax.plot(hist.index, hist.values, color=C_ACTUAL, lw=2, label="history")
    # 과거 마지막 점과 예측을 이어서 그리기
    x = [hist.index[-1], *forecast[TS_COL]]
    marker = "o" if len(forecast) == 1 else None  # 한 스텝뿐이면 예측 점을 표시
    ax.plot(x, [hist.iloc[-1], *forecast["median"]], color=C_COV, lw=2, marker=marker, ms=5,
            label="Chronos-2 forecast (median)")
    if q_lo is not None:
        _interval(ax, forecast[TS_COL], forecast[q_name(q_lo)], forecast[q_name(q_hi)], C_COV, 0.18, 10,
                  label=f"{q_lo*100:g}-{q_hi*100:g}% interval")
    if "arima_median" in forecast:
        ax.plot(x, [hist.iloc[-1], *forecast["arima_median"]], color=C_ARIMA, lw=2, marker=marker, ms=5,
                label="ARIMA baseline")
    ax.axvline(hist.index[-1], color=C_MUTED, lw=1)
    _style_axes(ax, f"Chronos-2 {fd.name} forecast - {cfg.target} (h={fd.horizon})", cfg.target)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_backtest(fd: FreqData, bt: pd.DataFrame, cfg: Config, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 창이 겹치면(--backtest-step < horizon) 그림이 겹쳐 보이지 않으므로, 마지막 창부터 겹치지 않는 창만 그림
    cuts = sorted(bt["cutoff"].unique())
    stride = -(-fd.horizon // backtest_step(cfg, fd))  # ceil(h / step)
    shown = cuts[::-1][::stride][::-1]
    n_all = len(cuts)
    bt = bt[bt["cutoff"].isin(shown)]
    first_cut = bt["cutoff"].min()
    start_pos = max(0, fd.history.index.get_loc(first_cut) - 2 * fd.horizon)
    actual = fd.history[cfg.target].iloc[start_pos:]
    fig, ax = plt.subplots(figsize=(12, 4.2), dpi=150)
    ax.plot(actual.index, actual.values, color=C_ACTUAL, lw=2, label="actual")
    styles = {"chronos2_univariate": (C_UNI, "Chronos-2 univariate"), "chronos2_covariates": (C_COV, "Chronos-2 + covariates"),
              "arima": (C_ARIMA, "ARIMA")}
    main_model = "chronos2_covariates" if "chronos2_covariates" in set(bt["model"]) else "chronos2_univariate"
    n_windows = bt["window"].nunique()
    bar = max(1.5, min(6.0, 300 / max(n_windows, 1)))  # h=1일 때 구간 막대 굵기 (창이 많을수록 가늘게)
    for model, (color, label) in styles.items():
        sub = bt[bt["model"] == model]
        for i, (_, g) in enumerate(sub.groupby("window")):
            # 창마다 시점이 하나뿐이면(h=1) 선이 그려지지 않으므로 점으로 표시
            ax.plot(g[TS_COL], g["median"], color=color, lw=2, marker="o" if len(g) == 1 else None, ms=4,
                    label=label if i == 0 else None)
            if model == main_model and g["q_lo"].notna().all():
                _interval(ax, g[TS_COL], g["q_lo"], g["q_hi"], color, 0.15, bar)
    for cut in sorted(bt["cutoff"].unique()):
        ax.axvline(cut, color=C_MUTED, lw=1)
    note = f", showing {len(shown)} non-overlapping" if len(shown) < n_all else ""
    _style_axes(ax, f"Backtest ({fd.name}, {n_all} windows x h={fd.horizon}{note})", cfg.target)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# 메인
# --------------------------------------------------------------------------------------
def run(cfg: Config, do_backtest: bool = True) -> None:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    if 0.5 not in cfg.quantiles:
        cfg.quantiles = sorted([*cfg.quantiles, 0.5])
    q_lo, q_hi = min(cfg.quantiles), max(cfg.quantiles)
    q_lo, q_hi = (q_lo, q_hi) if q_lo < 0.5 < q_hi else (None, None)
    if cfg.period_anchor not in ("auto", "calendar", "latest"):
        raise ValueError(f"period_anchor는 auto / calendar / latest 중 하나여야 합니다 (현재 '{cfg.period_anchor}').")

    # 1) 데이터 로드
    raw = load_daily(cfg.data_path, cfg.date_col, cfg.sheets)
    past_covs, future_covs = resolve_columns(cfg, raw)
    ret_covs = resolve_return_covariates(cfg, raw, future_covs)
    # Chronos-2에 들어가는 공변량: 과거 공변량 + 수익률 공변량(과거) + 미래 공변량
    covariate_cols = past_covs + ret_covs + future_covs
    source_cols = list(dict.fromkeys([*past_covs, *future_covs, *cfg.return_covariates]))
    raw = raw[[cfg.target, *source_cols]]
    raw = raw.loc[raw[cfg.target].first_valid_index() :]  # 타깃 시작 전 구간 제거

    daily_freq = detect_daily_freq(raw.index) if cfg.daily_freq == "auto" else cfg.daily_freq
    daily = regularize_daily(raw, daily_freq, cfg.fill_method)
    future_daily = build_future_daily(cfg, daily, future_covs, daily_freq)

    print("=" * 72)
    print("Chronos-2 공변량 기반 예측")
    print("=" * 72)
    print(f"데이터       : {cfg.data_path}  ({daily.index[0].date()} ~ {daily.index[-1].date()})")
    print(f"일간 빈도    : {daily_freq} ({'영업일, 휴일은 직전값으로 채움' if daily_freq == 'B' else '달력일'})")
    print(f"타깃         : {cfg.target}")
    print(f"과거 공변량  : {past_covs or '(없음)'}")
    print(f"미래 공변량  : {future_covs or '(없음)'}"
          + (f"  ← {cfg.future_data_path} (~{future_daily.index[-1].date()})" if future_covs else ""))
    if ret_covs:
        print(f"수익률 공변량: {ret_covs}  (로그 수익률, 과거 공변량으로 사용)")
    print(f"컨텍스트 길이: {cfg.context_length or '모델 최대(8192)'}")
    print(f"주간·월간 기준: {cfg.period_anchor}")

    report = column_report(raw, [cfg.target, *source_cols])
    print("\n변수별 데이터 기간 (원본 기준)")
    print(report.to_string(index=False))
    late = report.loc[report["start"] > report["start"].iloc[0], "column"].tolist()
    if late:
        print(f"  * {late}: 타깃보다 늦게 시작 → 그 이전 구간은 결측(NaN)으로 두고 Chronos-2가 처리합니다.")
    stale = report.loc[report["end"] < daily.index[-1].date(), "column"].tolist()
    if stale:
        print(f"  * {stale}: 마지막 날짜가 타깃보다 이름 → 마지막 값으로 채워집니다 (예: 미국 지표의 시차/휴일).")
    low = report.loc[~report["주기(추정)"].isin(["일간"]), "column"].tolist()
    if low:
        print(f"  * {low}: 일간보다 성긴 주기 → 다음 관측까지 직전 값이 유지되는 계단 형태로 들어갑니다.")
    print()

    datasets: dict[str, FreqData] = {}
    for key in cfg.freqs:
        fd = build_freq_data(key, cfg, daily, future_daily, future_covs, daily_freq, covariate_cols)
        datasets[key] = fd
        msg = f"[{FREQ_KO[key]}] 빈도={fd.label:<6} 길이={len(fd.history):>5}  예측={fd.horizon}스텝"
        if fd.dropped_period is not None:
            msg += f"  (미완성 구간 {fd.dropped_period.date()} 제외)"
        if fd.anchor == "latest":
            unit = "1주" if key == "W" else "1개월"
            msg += f"  (마지막 날짜 {fd.history.index[-1].date()} 기준 {unit} 간격 → 최신 데이터 반영)"
        print(msg)

    pipe = load_pipeline(cfg.model_id, cfg.device)

    all_metrics, summary = [], {"config": {k: str(v) for k, v in asdict(cfg).items()}, "results": {}}
    for key, fd in datasets.items():
        print(f"\n▶ [{FREQ_KO[key]}] 예측 중 ...")

        # 2) 백테스트
        if do_backtest and cfg.backtest_windows > 0:
            metrics, bt = run_backtest(pipe, fd, cfg, covariate_cols, future_covs)
            if not metrics.empty:
                all_metrics.append(metrics)
                plot_backtest(fd, bt, cfg, cfg.output_dir / f"backtest_{fd.name}.png")
                bt_out = bt.rename(columns={"q_lo": q_name(q_lo), "q_hi": q_name(q_hi)} if q_lo is not None else {})
                if q_lo is None:
                    bt_out = bt_out.drop(columns=["q_lo", "q_hi"])
                bt_out.to_csv(cfg.output_dir / f"backtest_predictions_{fd.name}.csv", index=False)
                print(metrics.drop(columns=["freq"]).to_string(index=False, float_format=lambda v: f"{v:,.4f}"))

        # 3) 최종 예측 (전체 과거 + 공변량)
        context = to_long(fd.history[[cfg.target, *covariate_cols]], "series")
        future_df = to_long(fd.future_known[future_covs], "series") if future_covs else None
        pred = chronos_predict(pipe, context, future_df, fd, cfg)
        forecast = pred[[TS_COL]].copy()
        forecast["median"] = pred[q_col(0.5)].to_numpy()
        for q in cfg.quantiles:
            if q != 0.5:
                forecast[q_name(q)] = pred[q_col(q)].to_numpy()
        arima_info = None
        if cfg.arima:
            ar = arima_forecast(fd.history[cfg.target], fd.horizon, cfg)
            forecast["arima_median"] = ar.quantiles[0.5]
            for q in cfg.quantiles:
                if q != 0.5:
                    forecast[f"arima_{q_name(q)}"] = ar.quantiles[q]
            arima_info = {"order": list(ar.order), "trend": ar.trend}
            print(f"  ARIMA 기준선: ARIMA{ar.order} trend={ar.trend} (최근 {min(cfg.arima_max_train, len(fd.history))}개 관측치)")
        if future_covs:
            forecast = forecast.merge(fd.future_known.reset_index(), on=TS_COL, how="left")

        forecast.to_csv(cfg.output_dir / f"forecast_{fd.name}.csv", index=False)
        fd.history.to_csv(cfg.output_dir / f"history_{fd.name}.csv")
        plot_forecast(fd, forecast, cfg, cfg.output_dir / f"forecast_{fd.name}.png", q_lo, q_hi)

        summary["results"][fd.name] = {
            "rule": fd.label,
            "period_anchor": fd.anchor if key != "D" else None,
            "history_length": len(fd.history),
            "history_end": str(fd.history.index[-1].date()),
            "dropped_incomplete_period": str(fd.dropped_period.date()) if fd.dropped_period is not None else None,
            "forecast_start": str(forecast[TS_COL].iloc[0].date()),
            "forecast_end": str(forecast[TS_COL].iloc[-1].date()),
            "arima": arima_info,
        }
        print(f"  예측 구간: {forecast[TS_COL].iloc[0].date()} ~ {forecast[TS_COL].iloc[-1].date()}"
              f"  → {cfg.output_dir / f'forecast_{fd.name}.csv'}")

    if all_metrics:
        metrics_all = pd.concat(all_metrics, ignore_index=True)
        metrics_all.to_csv(cfg.output_dir / "backtest_metrics.csv", index=False)
        summary["backtest_metrics"] = metrics_all.to_dict(orient="records")
    with open(cfg.output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n완료. 결과 폴더: {cfg.output_dir.resolve()}")


def parse_freq_ints(items: list[str] | None, defaults: dict[str, int], option: str) -> dict[str, int]:
    """'D=30 W=12 M=6' 형식 → {'D': 30, 'W': 12, 'M': 6} (defaults 위에 덮어씀)."""
    out = dict(defaults)
    for item in items or []:
        try:
            k, v = item.split("=")
            k = k.strip().upper()
            if k not in DEFAULT_HORIZONS:
                raise ValueError
            out[k] = int(v)
        except ValueError:
            raise SystemExit(f"{option} 형식 오류: '{item}' (예: D=30 W=12 M=6)")
    return out


def parse_horizons(items: list[str] | None) -> dict[str, int]:
    return parse_freq_ints(items, DEFAULT_HORIZONS, "--horizons")


def parse_args(argv: list[str] | None = None) -> tuple[Config, bool]:
    p = argparse.ArgumentParser(
        description="Chronos-2로 일간/주간/월간 공변량 기반 시계열 예측",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data", required=True, type=Path, help="일간 데이터 파일 (csv / xlsx / parquet)")
    p.add_argument("--target", required=True, help="예측할 타깃 컬럼명")
    p.add_argument("--date-col", default="auto", help="날짜 컬럼명 (auto: date/Date 또는 첫 번째 날짜형 컬럼)")
    p.add_argument("--sheets", nargs="+", default=None, help="엑셀에서 읽을 시트 (기본: 모든 시트를 날짜 기준 병합)")
    p.add_argument("--past-covariates", nargs="*", default=None,
                   help="과거값만 아는 공변량 컬럼들. 생략하면 나머지 숫자형 컬럼 전부, 빈 값으로 주면 사용 안 함")
    p.add_argument("--future-covariates", nargs="*", default=[], help="미래값도 아는 공변량 컬럼들")
    p.add_argument("--future-data", type=Path, default=None, help="미래 공변량의 예측 구간 값이 담긴 일간 파일")
    p.add_argument("--return-covariates", nargs="*", default=[],
                   help="로그 수익률로 바꿔 과거 공변량으로 추가할 컬럼들 (예: sox → sox_logret). "
                        "원래 수준값은 --past-covariates에 있을 때만 함께 들어갑니다")
    p.add_argument("--freqs", nargs="+", default=["D", "W", "M"], choices=["D", "W", "M"], help="예측할 주기")
    p.add_argument("--horizons", nargs="*", default=None, help="주기별 예측 스텝 수 (예: D=30 W=12 M=6)")
    p.add_argument("--backtest-windows", type=int, default=3, help="백테스트 창 개수 (0이면 생략)")
    p.add_argument("--backtest-step", nargs="*", default=None,
                   help="주기별 백테스트 창 간격 (예: D=5 W=1). 기본은 horizon과 같아 창이 겹치지 않음. "
                        "예측 기간이 다른 실행끼리 같은 평가 구간으로 비교할 때 사용")
    p.add_argument("--no-backtest", action="store_true", help="백테스트 생략")
    p.add_argument("--daily-freq", default="auto", choices=["auto", "D", "B"],
                   help="일간 빈도: D=달력일, B=영업일(주말 제외), auto=자동 판단")
    p.add_argument("--fill-method", default="ffill", choices=["ffill", "none"],
                   help="결측/휴일 처리: ffill=직전값, none=결측 그대로(Chronos-2가 처리)")
    p.add_argument("--period-anchor", default="auto", choices=["auto", "calendar", "latest"],
                   help="주간·월간 기간 기준: calendar=금요일 마감 주·월말(미완성 마지막 주·월 제외), "
                        "latest=마지막 데이터 날짜 기준 1주·1개월 간격, auto=마지막 주·월이 끝났으면 calendar 아니면 latest")
    p.add_argument("--keep-incomplete-period", action="store_true",
                   help="calendar 기준에서 아직 끝나지 않은 마지막 주/월도 그대로 사용 (auto에서는 calendar로 고정)")
    p.add_argument("--quantiles", nargs="+", type=float, default=[0.1, 0.5, 0.9], help="예측 분위수")
    p.add_argument("--model", default="amazon/chronos-2",
                   help="모델 ID (amazon/chronos-2, autogluon/chronos-2-small 등) 또는 로컬 경로")
    p.add_argument("--device", default="auto", help="auto / cuda / cpu / mps")
    p.add_argument("--context-length", type=int, default=DEFAULT_CONTEXT_LENGTH,
                   help="Chronos-2에 넣는 최대 과거 길이. 0이면 모델 최대(8192)")
    p.add_argument("--output-dir", type=Path, default=Path("outputs"), help="결과 저장 폴더")
    p.add_argument("--no-arima", action="store_true", help="ARIMA 기준선 생략")
    p.add_argument("--arima-max-train", type=int, default=1000, help="ARIMA 학습에 쓸 최근 관측치 수")
    p.add_argument("--arima-max-pq", type=int, default=2, help="auto-ARIMA의 p, q 탐색 상한")
    p.add_argument("--arima-max-d", type=int, default=2, help="auto-ARIMA의 차분 차수 상한")
    p.add_argument("--arima-log", action="store_true", help="ARIMA를 로그 변환한 타깃에 적합 (양수 시계열)")
    a = p.parse_args(argv)

    cfg = Config(
        data_path=a.data,
        target=a.target,
        date_col=a.date_col,
        sheets=a.sheets,
        past_covariates=a.past_covariates,
        future_covariates=a.future_covariates,
        future_data_path=a.future_data,
        return_covariates=list(a.return_covariates or []),
        freqs=list(dict.fromkeys(f.upper() for f in a.freqs)),
        horizons=parse_horizons(a.horizons),
        backtest_step=parse_freq_ints(a.backtest_step, {}, "--backtest-step"),
        backtest_windows=a.backtest_windows,
        daily_freq=a.daily_freq,
        fill_method=a.fill_method,
        keep_incomplete_period=a.keep_incomplete_period,
        period_anchor=a.period_anchor,
        quantiles=sorted(set(a.quantiles)),
        model_id=a.model,
        device=a.device,
        context_length=a.context_length if a.context_length and a.context_length > 0 else None,
        output_dir=a.output_dir,
        arima=not a.no_arima,
        arima_max_train=a.arima_max_train,
        arima_max_pq=a.arima_max_pq,
        arima_max_d=a.arima_max_d,
        arima_log=a.arima_log,
    )
    return cfg, not a.no_backtest


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=FutureWarning)
    config, backtest = parse_args()
    try:
        run(config, do_backtest=backtest)
    except ValueError as e:
        print(f"\n[오류] {e}", file=sys.stderr)
        sys.exit(1)
