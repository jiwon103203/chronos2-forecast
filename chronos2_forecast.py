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

# 그래프 색상 (categorical 고정 순서)
C_ACTUAL = "#257de0"  # 실제값 / 과거값
C_COV = "#f47230"  # Chronos-2 + 공변량
C_UNI = "#00b894"  # Chronos-2 단변량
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
    date_col: str = "date"
    past_covariates: list[str] | None = None  # None → 자동(나머지 숫자형 컬럼 전부)
    future_covariates: list[str] = field(default_factory=list)
    future_data_path: Path | None = None
    freqs: list[str] = field(default_factory=lambda: ["D", "W", "M"])
    horizons: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_HORIZONS))
    backtest_windows: int = 3
    daily_freq: str = "auto"  # auto | D (달력일) | B (영업일)
    fill_method: str = "ffill"  # ffill | none
    keep_incomplete_period: bool = False
    quantiles: list[float] = field(default_factory=lambda: [0.1, 0.5, 0.9])
    model_id: str = "amazon/chronos-2"
    device: str = "auto"
    context_length: int | None = None
    output_dir: Path = Path("outputs")


@dataclass
class FreqData:
    key: str  # D / W / M
    rule: str  # pandas 빈도 문자열 (B, D, W-FRI, ME ...)
    horizon: int
    history: pd.DataFrame  # index=timestamp, columns=[target, *covariates]
    future_known: pd.DataFrame | None  # index=예측 시점, columns=미래 공변량
    dropped_period: pd.Timestamp | None  # 미완성이라 제외한 마지막 구간

    @property
    def name(self) -> str:
        return FREQ_NAMES[self.key]


# --------------------------------------------------------------------------------------
# 데이터 읽기 / 정리
# --------------------------------------------------------------------------------------
def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in (".csv", ".txt"):
        return pd.read_csv(path)
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(path)  # openpyxl 필요
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"지원하지 않는 파일 형식입니다: {path} (csv / xlsx / parquet 지원)")


def load_daily(path: Path, date_col: str) -> pd.DataFrame:
    raw = read_table(path)
    if date_col not in raw.columns:
        raise ValueError(f"'{path.name}'에 날짜 컬럼 '{date_col}'이 없습니다. 컬럼 목록: {list(raw.columns)}")
    df = raw.copy()
    df[date_col] = pd.to_datetime(df[date_col]).dt.normalize()
    df = df.sort_values(date_col).drop_duplicates(subset=date_col, keep="last")
    return df.set_index(date_col)


def detect_daily_freq(index: pd.DatetimeIndex) -> str:
    """주말 데이터가 거의 없으면 영업일(B), 아니면 달력일(D)로 판단."""
    weekend_share = float((index.dayofweek >= 5).mean())
    return "B" if weekend_share < 0.02 else "D"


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


def future_timestamps(last_ts: pd.Timestamp, rule: str, horizon: int) -> pd.DatetimeIndex:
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
) -> FreqData:
    rule = period_rule(key, daily_freq)
    horizon = int(cfg.horizons[key])
    hist = daily.copy() if key == "D" else resample_last(daily, rule, cfg.fill_method)

    # 마지막 주/월이 아직 끝나지 않았으면 그 구간의 'last' 값은 기간 말 값이 아니므로 제외
    dropped = None
    if key != "D" and not cfg.keep_incomplete_period:
        last_label = hist.index[-1]
        if daily.index[-1] < last_daily_step_in_period(last_label, daily_freq):
            dropped = last_label
            hist = hist.iloc[:-1]

    future_known = None
    if future_covs:
        fts = future_timestamps(hist.index[-1], rule, horizon)
        need_until = last_daily_step_in_period(fts[-1], daily_freq)
        if future_daily.index[-1] < need_until:
            raise ValueError(
                f"[{FREQ_KO[key]}] 미래 공변량 값이 {need_until.date()}까지 필요하지만 "
                f"{future_daily.index[-1].date()}까지만 있습니다. 미래 공변량 파일을 늘리거나 horizon을 줄여주세요."
            )
        fk = future_daily if key == "D" else resample_last(future_daily, rule, cfg.fill_method)
        future_known = fk.reindex(fts)
        future_known.index.name = TS_COL

    return FreqData(key, rule, horizon, hist, future_known, dropped)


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


def run_backtest(
    pipe, fd: FreqData, cfg: Config, covariate_cols: list[str], future_covs: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """최근 구간을 겹치지 않는 n개 창으로 떼어 내 예측 → 실제값과 비교 (rolling-origin).
    모든 창을 item_id로 구분해 한 번의 호출로 일괄 예측합니다."""
    hist, h = fd.history, fd.horizon
    n = len(hist)
    min_context = max(2 * h, 10)
    cutoffs = [n - i * h for i in range(cfg.backtest_windows, 0, -1) if n - i * h >= min_context]
    if not cutoffs:
        print(f"  ! [{FREQ_KO[fd.key]}] 데이터가 짧아 백테스트를 건너뜁니다 (필요: {min_context + h}개 이상, 현재 {n}개).")
        return pd.DataFrame(), pd.DataFrame()
    if len(cutoffs) < cfg.backtest_windows:
        print(f"  ! [{FREQ_KO[fd.key]}] 데이터 길이 때문에 백테스트 창을 {len(cutoffs)}개만 사용합니다.")

    uni_ctx, cov_ctx, cov_fut, actual_rows, naive_rows = [], [], [], [], []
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

    q_lo, q_hi = min(cfg.quantiles), max(cfg.quantiles)
    q_lo, q_hi = (q_lo, q_hi) if q_lo < 0.5 < q_hi else (None, None)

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

    actual = pd.concat(actual_rows)
    bt = pd.concat(preds).merge(actual, on=[ID_COL, TS_COL], how="inner")
    bt = bt.rename(columns={ID_COL: "window"})
    bt.insert(0, "freq", fd.name)

    rows = []
    for model, g in bt.groupby("model", sort=False):
        rows.append({"freq": fd.name, "model": model, "n_windows": len(cutoffs), **compute_metrics(g, q_lo, q_hi)})
    metrics = pd.DataFrame(rows)
    naive_mae = metrics.loc[metrics["model"] == "naive_last_value", "MAE"]
    if len(naive_mae) and naive_mae.iloc[0] > 0:
        metrics["MAE_vs_naive"] = metrics["MAE"] / naive_mae.iloc[0]
    return metrics, bt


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
    ax.plot(x, [hist.iloc[-1], *forecast["median"]], color=C_COV, lw=2, label="forecast (median)")
    if q_lo is not None:
        ax.fill_between(
            forecast[TS_COL], forecast[q_name(q_lo)], forecast[q_name(q_hi)],
            color=C_COV, alpha=0.18, lw=0, label=f"{int(q_lo*100)}-{int(q_hi*100)}% interval",
        )
    ax.axvline(hist.index[-1], color=C_MUTED, lw=1)
    _style_axes(ax, f"Chronos-2 {fd.name} forecast - {cfg.target} (h={fd.horizon})", cfg.target)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_backtest(fd: FreqData, bt: pd.DataFrame, cfg: Config, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    first_cut = bt["cutoff"].min()
    start_pos = max(0, fd.history.index.get_loc(first_cut) - 2 * fd.horizon)
    actual = fd.history[cfg.target].iloc[start_pos:]
    fig, ax = plt.subplots(figsize=(12, 4.2), dpi=150)
    ax.plot(actual.index, actual.values, color=C_ACTUAL, lw=2, label="actual")
    styles = {"chronos2_univariate": (C_UNI, "Chronos-2 univariate"), "chronos2_covariates": (C_COV, "Chronos-2 + covariates")}
    for model, (color, label) in styles.items():
        sub = bt[bt["model"] == model]
        for i, (_, g) in enumerate(sub.groupby("window")):
            ax.plot(g[TS_COL], g["median"], color=color, lw=2, label=label if i == 0 else None)
            if model == "chronos2_covariates" or "chronos2_covariates" not in set(bt["model"]):
                if g["q_lo"].notna().all():
                    ax.fill_between(g[TS_COL], g["q_lo"], g["q_hi"], color=color, alpha=0.15, lw=0)
    for cut in sorted(bt["cutoff"].unique()):
        ax.axvline(cut, color=C_MUTED, lw=1)
    _style_axes(ax, f"Backtest ({fd.name}, {bt['window'].nunique()} windows x h={fd.horizon})", cfg.target)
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

    # 1) 데이터 로드
    raw = load_daily(cfg.data_path, cfg.date_col)
    past_covs, future_covs = resolve_columns(cfg, raw)
    covariate_cols = past_covs + future_covs
    raw = raw[[cfg.target, *covariate_cols]]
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

    datasets: dict[str, FreqData] = {}
    for key in cfg.freqs:
        fd = build_freq_data(key, cfg, daily, future_daily, future_covs, daily_freq)
        datasets[key] = fd
        msg = f"[{FREQ_KO[key]}] 빈도={fd.rule:<6} 길이={len(fd.history):>5}  예측={fd.horizon}스텝"
        if fd.dropped_period is not None:
            msg += f"  (미완성 구간 {fd.dropped_period.date()} 제외)"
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
        if future_covs:
            forecast = forecast.merge(fd.future_known.reset_index(), on=TS_COL, how="left")

        forecast.to_csv(cfg.output_dir / f"forecast_{fd.name}.csv", index=False)
        fd.history.to_csv(cfg.output_dir / f"history_{fd.name}.csv")
        plot_forecast(fd, forecast, cfg, cfg.output_dir / f"forecast_{fd.name}.png", q_lo, q_hi)

        summary["results"][fd.name] = {
            "rule": fd.rule,
            "history_length": len(fd.history),
            "history_end": str(fd.history.index[-1].date()),
            "dropped_incomplete_period": str(fd.dropped_period.date()) if fd.dropped_period is not None else None,
            "forecast_start": str(forecast[TS_COL].iloc[0].date()),
            "forecast_end": str(forecast[TS_COL].iloc[-1].date()),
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


def parse_horizons(items: list[str] | None) -> dict[str, int]:
    horizons = dict(DEFAULT_HORIZONS)
    for item in items or []:
        try:
            k, v = item.split("=")
            k = k.strip().upper()
            if k not in DEFAULT_HORIZONS:
                raise ValueError
            horizons[k] = int(v)
        except ValueError:
            raise SystemExit(f"--horizons 형식 오류: '{item}' (예: D=30 W=12 M=6)")
    return horizons


def parse_args(argv: list[str] | None = None) -> tuple[Config, bool]:
    p = argparse.ArgumentParser(
        description="Chronos-2로 일간/주간/월간 공변량 기반 시계열 예측",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data", required=True, type=Path, help="일간 데이터 파일 (csv / xlsx / parquet)")
    p.add_argument("--target", required=True, help="예측할 타깃 컬럼명")
    p.add_argument("--date-col", default="date", help="날짜 컬럼명")
    p.add_argument("--past-covariates", nargs="*", default=None,
                   help="과거값만 아는 공변량 컬럼들. 생략하면 나머지 숫자형 컬럼 전부, 빈 값으로 주면 사용 안 함")
    p.add_argument("--future-covariates", nargs="*", default=[], help="미래값도 아는 공변량 컬럼들")
    p.add_argument("--future-data", type=Path, default=None, help="미래 공변량의 예측 구간 값이 담긴 일간 파일")
    p.add_argument("--freqs", nargs="+", default=["D", "W", "M"], choices=["D", "W", "M"], help="예측할 주기")
    p.add_argument("--horizons", nargs="*", default=None, help="주기별 예측 스텝 수 (예: D=30 W=12 M=6)")
    p.add_argument("--backtest-windows", type=int, default=3, help="백테스트 창 개수 (0이면 생략)")
    p.add_argument("--no-backtest", action="store_true", help="백테스트 생략")
    p.add_argument("--daily-freq", default="auto", choices=["auto", "D", "B"],
                   help="일간 빈도: D=달력일, B=영업일(주말 제외), auto=자동 판단")
    p.add_argument("--fill-method", default="ffill", choices=["ffill", "none"],
                   help="결측/휴일 처리: ffill=직전값, none=결측 그대로(Chronos-2가 처리)")
    p.add_argument("--keep-incomplete-period", action="store_true",
                   help="아직 끝나지 않은 마지막 주/월도 그대로 사용")
    p.add_argument("--quantiles", nargs="+", type=float, default=[0.1, 0.5, 0.9], help="예측 분위수")
    p.add_argument("--model", default="amazon/chronos-2",
                   help="모델 ID (amazon/chronos-2, autogluon/chronos-2-small 등) 또는 로컬 경로")
    p.add_argument("--device", default="auto", help="auto / cuda / cpu / mps")
    p.add_argument("--context-length", type=int, default=None, help="사용할 최대 과거 길이 (기본: 모델 최대 8192)")
    p.add_argument("--output-dir", type=Path, default=Path("outputs"), help="결과 저장 폴더")
    a = p.parse_args(argv)

    cfg = Config(
        data_path=a.data,
        target=a.target,
        date_col=a.date_col,
        past_covariates=a.past_covariates,
        future_covariates=a.future_covariates,
        future_data_path=a.future_data,
        freqs=list(dict.fromkeys(f.upper() for f in a.freqs)),
        horizons=parse_horizons(a.horizons),
        backtest_windows=a.backtest_windows,
        daily_freq=a.daily_freq,
        fill_method=a.fill_method,
        keep_incomplete_period=a.keep_incomplete_period,
        quantiles=sorted(set(a.quantiles)),
        model_id=a.model,
        device=a.device,
        context_length=a.context_length,
        output_dir=a.output_dir,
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
