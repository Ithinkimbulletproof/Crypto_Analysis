"""Real Multi-Timeframe features (Фаза 3.1).

Строит НАСТОЯЩИЕ 4h/1d свечи из непрерывного 1h-потока корректной OHLC-агрегацией
(open=first, high=max, low=min, close=last, volume=sum) — в отличие от старого
``create_multitimeframe_features``, который брал только close через ``iloc[::period]``
и терял high/low. Для непрерывной 1h-истории такой ресемпл математически эквивалентен
свечам, которые отдаёт биржа, поэтому отдельный CCXT-fetch/таблица не требуются.

Защита от look-ahead: значение higher-TF индикатора становится известно только в момент
ЗАКРЫТИЯ соответствующего бара, поэтому htf-фичи мапятся на 1h-таймлайн через
``merge_asof(direction="backward")`` по времени закрытия бара (start + период).

Chunk-aware: ресемпл и индикаторы считаются отдельно внутри каждой (series, chunk_id)
группы, поэтому 4h/1d бары не склеиваются через простои сборщика / выключения ПК.
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

OHLC_COLS = ("open_price", "high_price", "low_price", "close_price")

HTF_RULES = {
    "4h": ("4h", pd.Timedelta(hours=4)),
    "1d": ("1D", pd.Timedelta(days=1)),
}

_F4_COLS = (
    "mtf_4h_trend_direction",
    "mtf_4h_rsi",
    "mtf_4h_macd_signal",
    "mtf_4h_bb_position",
    "mtf_4h_atr_normalized",
    "mtf_4h_adx",
)
_F1D_COLS = (
    "mtf_1d_trend_direction",
    "mtf_1d_rsi",
    "mtf_1d_above_sma200",
    "mtf_1d_bb_width",
    "mtf_1d_volume_trend",
)
_CONSENSUS_COLS = ("mtf_consensus_long", "mtf_consensus_short", "mtf_alignment")

MTF_FEATURE_COLUMNS = tuple(_F4_COLS) + tuple(_F1D_COLS) + tuple(_CONSENSUS_COLS)


def _ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False, min_periods=1).mean()


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = (delta.where(delta > 0, 0.0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(window=window).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = gain / loss
    return 100 - (100 / (1 + rs))


def _macd_hist(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.Series:
    macd_line = close.ewm(span=fast).mean() - close.ewm(span=slow).mean()
    signal_line = macd_line.ewm(span=signal).mean()
    return macd_line - signal_line


def _bb(close: pd.Series, window: int = 20, std_dev: float = 2.0):
    sma = close.rolling(window=window).mean()
    std = close.rolling(window=window).std()
    upper = sma + std * std_dev
    lower = sma - std * std_dev
    span = (upper - lower).replace(0, np.nan)
    position = (close - sma) / span
    width = span / sma.replace(0, np.nan)
    return position, width


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    tr = pd.concat(
        [high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=window).mean()


def _adx(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    up = high.diff()
    down = -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=high.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=high.index)
    tr = pd.concat(
        [high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=window, min_periods=window).mean().replace(0, np.nan)
    plus_di = 100 * plus_dm.rolling(window=window, min_periods=window).mean() / atr
    minus_di = 100 * minus_dm.rolling(window=window, min_periods=window).mean() / atr
    di_sum = (plus_di + minus_di).replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / di_sum
    return dx.rolling(window=window, min_periods=window).mean()


def _resample_ohlcv(g: pd.DataFrame, rule: str) -> pd.DataFrame:
    agg = {
        "open_price": "first",
        "high_price": "max",
        "low_price": "min",
        "close_price": "last",
    }
    if "volume" in g.columns:
        agg["volume"] = "sum"
    bars = g.resample(rule, label="left", closed="left", origin="epoch").agg(agg)
    return bars.dropna(subset=["close_price"])


def _htf_features_4h(bars: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=bars.index)
    if bars.empty:
        for c in _F4_COLS:
            out[c] = pd.Series(dtype="float64")
        return out
    close = bars["close_price"]
    out["mtf_4h_trend_direction"] = np.sign(_ema(close, 20) - _ema(close, 50)).fillna(0.0)
    out["mtf_4h_rsi"] = _rsi(close)
    out["mtf_4h_macd_signal"] = np.sign(_macd_hist(close)).fillna(0.0)
    position, _ = _bb(close)
    out["mtf_4h_bb_position"] = position
    out["mtf_4h_atr_normalized"] = _atr(
        bars["high_price"], bars["low_price"], close
    ) / close.replace(0, np.nan)
    out["mtf_4h_adx"] = _adx(bars["high_price"], bars["low_price"], close)
    return out


def _htf_features_1d(bars: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=bars.index)
    if bars.empty:
        for c in _F1D_COLS:
            out[c] = pd.Series(dtype="float64")
        return out
    close = bars["close_price"]
    out["mtf_1d_trend_direction"] = np.sign(_ema(close, 20) - _ema(close, 50)).fillna(0.0)
    out["mtf_1d_rsi"] = _rsi(close)
    sma200 = close.rolling(200, min_periods=1).mean()
    out["mtf_1d_above_sma200"] = (close > sma200).astype(float)
    _, width = _bb(close)
    out["mtf_1d_bb_width"] = width
    if "volume" in bars.columns:
        vol_ma = bars["volume"].rolling(20, min_periods=1).mean()
        out["mtf_1d_volume_trend"] = np.sign(bars["volume"] - vol_ma).fillna(0.0)
    else:
        out["mtf_1d_volume_trend"] = 0.0
    return out


def _process_group(gwork: pd.DataFrame) -> pd.DataFrame:
    """gwork: columns _ts (datetime), _oi (orig index), OHLCV. Sorted внутри."""
    gwork = gwork.sort_values("_ts")
    g = gwork.set_index("_ts")

    dir_1h = np.sign(_ema(g["close_price"], 20) - _ema(g["close_price"], 50)).fillna(0.0)

    block = pd.DataFrame({"_oi": gwork["_oi"].values})

    for label, cols, feat_fn in (
        ("4h", _F4_COLS, _htf_features_4h),
        ("1d", _F1D_COLS, _htf_features_1d),
    ):
        rule, period = HTF_RULES[label]
        bars = _resample_ohlcv(g, rule)
        feats = feat_fn(bars)
        if feats.empty:
            for c in cols:
                block[c] = np.nan
            continue
        feats = feats.copy()
        feats.index = bars.index + period
        feats.index.name = "_ct"
        feats = feats.reset_index()
        merged = pd.merge_asof(
            gwork[["_ts"]].reset_index(drop=True),
            feats.sort_values("_ct"),
            left_on="_ts",
            right_on="_ct",
            direction="backward",
        )
        for c in cols:
            block[c] = merged[c].values

    d1 = dir_1h.values
    d4 = block["mtf_4h_trend_direction"].fillna(0.0).values
    dd = block["mtf_1d_trend_direction"].fillna(0.0).values
    long_votes = (d1 > 0).astype(int) + (d4 > 0).astype(int) + (dd > 0).astype(int)
    short_votes = (d1 < 0).astype(int) + (d4 < 0).astype(int) + (dd < 0).astype(int)
    block["mtf_consensus_long"] = long_votes
    block["mtf_consensus_short"] = short_votes
    block["mtf_alignment"] = ((long_votes == 3) | (short_votes == 3)).astype(int)

    return block.set_index("_oi")


def add_mtf_features(
    df: pd.DataFrame,
    *,
    time_col: str = "date",
    series_col: str = "series",
    chunk_col: str = "chunk_id",
) -> pd.DataFrame:
    """Добавляет настоящие 4h/1d MTF-фичи + MTF consensus. No-op при нехватке данных."""
    if df is None or len(df) == 0:
        return df.copy() if df is not None else df
    if not all(c in df.columns for c in OHLC_COLS):
        return df.copy()
    if time_col not in df.columns:
        logger.warning("MTF: нет колонки '%s' — real-MTF фичи пропущены", time_col)
        return df.copy()

    out = df.copy()
    ts = pd.to_datetime(out[time_col], utc=True, errors="coerce")

    for c in MTF_FEATURE_COLUMNS:
        out[c] = np.nan

    work = pd.DataFrame(
        {
            "_ts": ts.values,
            "_oi": out.index.values,
            "open_price": out["open_price"].values,
            "high_price": out["high_price"].values,
            "low_price": out["low_price"].values,
            "close_price": out["close_price"].values,
        }
    )
    if "volume" in out.columns:
        work["volume"] = out["volume"].values

    group_cols = []
    if series_col in out.columns and out[series_col].nunique(dropna=False) > 1:
        work[series_col] = out[series_col].values
        group_cols.append(series_col)
    if chunk_col in out.columns:
        work[chunk_col] = out[chunk_col].values
        group_cols.append(chunk_col)

    work = work.dropna(subset=["_ts"])
    if work.empty:
        return out

    if group_cols:
        blocks = [
            _process_group(gw)
            for _, gw in work.groupby(group_cols, sort=False, dropna=False)
        ]
        result = pd.concat(blocks)
    else:
        result = _process_group(work)

    for c in MTF_FEATURE_COLUMNS:
        out.loc[result.index, c] = result[c].values

    return out


def mtf_confidence_modifier(
    signal_side: str,
    *,
    mtf_4h_trend_direction: float = 0.0,
    mtf_1d_trend_direction: float = 0.0,
    consensus_long: int = 0,
    consensus_short: int = 0,
) -> float:
    """Множитель уверенности по MTF-подтверждению (для live-интеграции в Фазе 6.0).

    Higher-TF против сигнала → штраф; полный consensus (3/3) → буст. Чистая функция,
    не трогает торговый путь, пока не подключена в predictions/live_monitor.
    """
    side = (signal_side or "").upper()
    if side not in ("LONG", "SHORT"):
        return 1.0

    modifier = 1.0
    if side == "LONG":
        if mtf_4h_trend_direction < 0:
            modifier *= 0.80
        if mtf_1d_trend_direction < 0:
            modifier *= 0.70
        if consensus_long >= 3:
            modifier *= 1.15
    else:
        if mtf_4h_trend_direction > 0:
            modifier *= 0.80
        if mtf_1d_trend_direction > 0:
            modifier *= 0.70
        if consensus_short >= 3:
            modifier *= 1.15

    return float(modifier)
