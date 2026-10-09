"""Попытка 37: контракт данных и модели ML-ансамбля для тайминга ликвидных перпов.

Спецификация — research/README.md, раздел «Попытка 37: ML-ансамбль для
тайминга ликвидных перпов — предрегистрация». Здесь всё, что входит в
`code_sha256` замороженного JSON вместе с `ml_hpo37.py`: даты и календари,
инструменты и жизни контрактов, признаки, метка, фильтр HMM, панель, purge,
канонический хэш данных, пять моделей и учёт книги. Скрипты попытки —
`ml_hpo37.py` (поиск гиперпараметров, запускает владелец) и `ml_timing37.py`
(скачивание, шаги 1 и 2).

Главное правило модуля: ни одна функция не смотрит дальше даты строки.
Признаки дня t считаются по барам ≤ t, метка — отдельной функцией, которую шаг
1 для периода проверки не вызывает. Фильтр HMM — только прямой проход:
`predict_proba`, `decode` и `score_samples` hmmlearn сглаживают и смотрят в
будущее, и здесь не вызываются ни для чего, кроме тестов.
"""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import evaluate_net_alpha as ev
from . import experiment_common as ec
from . import trend_timing as tt
from .common import DATA_DIR
from .funding_neutral_sorts import trial_threshold_sigma

# ════════════════════════════════════════════════════════════════
# Счётчик, пороги, даты
# ════════════════════════════════════════════════════════════════

TRIALS = 37
C2_T = 1.5
C3_T = 1.5
FAST_WINDOW = 13
FAST_MIN = 8
POOL_WEEKS = 26
FORWARD_E = 20.0

UTC = "UTC"


def ts(day: str) -> pd.Timestamp:
    return pd.Timestamp(day, tz=UTC)


def threshold() -> float:
    """trial_threshold_sigma(37) = 2.1585; прежние счётчики не трогаются."""
    return trial_threshold_sigma(TRIALS)


ATTEMPT_DIR = DATA_DIR / "attempt37"
KLINES = ATTEMPT_DIR / "perp_klines.parquet"
PREMIUM = ATTEMPT_DIR / "premium.parquet"
FUNDING = ATTEMPT_DIR / "funding.parquet"
METRICS_BTC = ATTEMPT_DIR / "metrics_btc.parquet"
MANIFEST = ATTEMPT_DIR / "manifest.csv"
SPOT_PANEL = DATA_DIR / "panel" / "daily_ohlcv_usdt_2017.parquet"

DATA_END = ts("2026-08-31")
DISC_END = ts("2021-12-31")  # последняя метка и последний бар поиска
DISC_LAST_ROW = ts("2021-12-24")
DISC_FIRST = ts("2020-07-04")  # первый день, когда допущено 15 перпов
DISC_DAYS = 539
HASH_FIRST = ts("2020-04-24")  # строки признаков в хэше discovery
HMM_OBS_START = ts("2020-01-14")
P_FIRST = ts("2022-01-03")
P_LAST = ts("2026-08-24")
P_POST_FIRST = ts("2022-11-21")
B_LAST = ts("2022-11-14")
EXPECTED = {"P": 243, "P_post": 197, "B": 46, "refits": 19, "hmm": 77}

# Фолды поиска: (имя, первая дата проверки, последняя дата проверки).
FOLDS = (
    ("V1", ts("2021-01-01"), ts("2021-03-31")),
    ("V2", ts("2021-04-01"), ts("2021-06-30")),
    ("V3", ts("2021-07-01"), ts("2021-09-30")),
    ("V4", ts("2021-10-01"), DISC_LAST_ROW),
)
HORIZON = 7
GAP = 15  # строка обучения s ≤ S − 15: purge 7 (метка до S − 8) и embargo 7
LIFE_PAUSE = 7  # пауза дольше 7 дней — новая жизнь контракта

MIN_BARS = 150
MEDIAN_BARS = 61
WINDOW = 72  # окно полноты признаков и наибольший seq_len LSTM
PANEL_N = 15
BASKET_N = 10
FETCH_TOP = 30
MIN_PANEL = 10

CAPITAL = 100_000.0
SIGMA_REF = 0.025
FEE_PERP = 0.00055
CLIP = 5.0
MAX_WEEKLY_R = 5.0
MAX_BROKEN = 0.01
MAX_GAP_LABEL = 0.005
MAX_BAD_TAKER = 0.0001

PERP_RE = re.compile(r"^[A-Z0-9]+USDT$")

# Перп с множителем -> спот (таблица И3). LUNA: старый перп обслуживал спот
# до разрыва номинала 2022-05-31, новый LUNA2USDT — после.
PERP_TO_SPOT = {
    "1000BONKUSDT": "BONKUSDT",
    "1000BTTCUSDT": "BTTCUSDT",
    "1000FLOKIUSDT": "FLOKIUSDT",
    "1000LUNCUSDT": "LUNCUSDT",
    "1000PEPEUSDT": "PEPEUSDT",
    "1000SHIBUSDT": "SHIBUSDT",
    "1000XECUSDT": "XECUSDT",
}
LUNA_BREAK = ts("2022-05-31")

# Закрытый список не-монет (страховка к правилу живой спотовой пары).
EXCLUDED_BASES = frozenset(
    tt.PEGGED_BASES
    | tt.FTX_LEVERAGED_BASES
    | {
        "USDC", "BUSD", "TUSD", "USDP", "FDUSD", "DAI", "USDE", "EUR", "GBP", "AUD",
        "BTCDOM", "DEFI", "FOOTBALL", "BLUEBIRD",
        "XAU", "XAG", "XPT", "XPD", "XAUT", "PAXG", "COPPER", "CL", "BZ", "NG",
        "AAPL", "AMZN", "GOOGL", "META", "MSFT", "MSTR", "NVDA", "TSLA", "COIN",
        "HOOD", "WMT", "XOM", "SPY", "QQQ",
    }
)  # fmt: skip

FEATURES = (
    "ret_1", "ret_3", "ret_7", "ret_14", "ret_30", "ret_60",
    "ma_gap_20", "dd_60", "vol_ratio", "range_1",
    "qv_1", "qv_7",
    "tb_1", "tb_7", "tb_dev",
    "fund_1", "fund_7", "fund_dev",
    "prem_1", "prem_dev",
    "btc_ret_7", "btc_ret_30", "rel_30", "mkt_fund_7",
    "hmm_mid", "hmm_high",
)  # fmt: skip
assert len(FEATURES) == 26

# Группы для ablation во вскрытии модели.
GROUPS = {
    "цена и риск": ("ret_1", "ret_3", "ret_7", "ret_14", "ret_30", "ret_60",
                    "ma_gap_20", "dd_60", "vol_ratio", "range_1", "rel_30"),
    "объём": ("qv_1", "qv_7"),
    "taker": ("tb_1", "tb_7", "tb_dev"),
    "фондирование": ("fund_1", "fund_7", "fund_dev", "mkt_fund_7"),
    "премия": ("prem_1", "prem_dev"),
    "BTC": ("btc_ret_7", "btc_ret_30"),
    "HMM": ("hmm_mid", "hmm_high"),
}  # fmt: skip
assert sorted(sum(GROUPS.values(), ())) == sorted(FEATURES)

MODELS = ("logreg", "xgb", "lgb", "catboost", "lstm")
BUDGETS = {"logreg": 40, "xgb": 100, "lgb": 100, "catboost": 100, "lstm": 25}
SEED = 42
THREADS = 8

# Пространства — param_grids Django дословно
# (crypto_project/crypto_analysis/ml_models/hyperparams_tuner.py, строки 440–492).
# Правило типов: пара целых — suggest_int, пара дробных — suggest_float;
# C и lr — по логарифмической шкале; список — suggest_categorical.
SPACES: dict[str, dict] = {
    "xgb": {
        "n_estimators": (300, 1500),
        "max_depth": (3, 10),
        "learning_rate": (0.005, 0.15),
        "subsample": (0.6, 1.0),
        "colsample_bytree": (0.4, 0.9),
        "reg_alpha": (0, 5),
        "reg_lambda": (0, 5),
        "min_child_weight": (1, 10),
        "gamma": (0, 3),
    },
    "lgb": {
        "n_estimators": (300, 1500),
        "learning_rate": (0.005, 0.15),
        "num_leaves": (20, 200),
        "max_depth": (3, 10),
        "subsample": (0.6, 1.0),
        "colsample_bytree": (0.4, 0.9),
        "reg_alpha": (0, 5),
        "reg_lambda": (0, 5),
        "min_child_samples": (20, 100),
        "min_child_weight": (0.001, 10),
    },
    "catboost": {
        "iterations": (300, 1500),
        "depth": (4, 10),
        "learning_rate": (0.005, 0.15),
        "l2_leaf_reg": (1, 15),
        "border_count": (32, 255),
        "bagging_temperature": (0, 5),
        "random_strength": (0, 5),
    },
    "logreg": {"C": (1e-3, 1e2), "penalty": ["l1", "l2"]},
    "lstm": {
        "hidden_size": [64, 128, 256],
        "num_layers": (1, 3),
        "dropout": (0.1, 0.5),
        "lr": (1e-4, 1e-2),
        "attention_heads": [1, 2, 4],
        "seq_len": [24, 48, 72],
    },
}
LOG_SCALE = {"C", "lr"}


class Breakage(RuntimeError):
    """Поломка: данные или конвейер не соответствуют регистрации. Вердикта нет."""


# ════════════════════════════════════════════════════════════════
# Календари
# ════════════════════════════════════════════════════════════════


def mondays(first: pd.Timestamp, last: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(first, last, freq="W-MON")


def samples() -> dict[str, pd.DatetimeIndex]:
    """Выборки периода проверки: P, P_post, B, годы. Ряд D один, это его срезы."""
    p = mondays(P_FIRST, P_LAST)
    cuts = {"P": p, "P_post": p[p >= P_POST_FIRST], "B": p[p <= B_LAST]}
    for year in range(2022, 2027):
        cuts[str(year)] = p[p.year == year]
    return cuts


def refit_dates() -> pd.DatetimeIndex:
    """Начала кварталов 2022-01-01 … 2026-07-01: 19 перефитов."""
    return pd.date_range(ts("2022-01-01"), ts("2026-07-01"), freq="QS")


def hmm_months() -> pd.DatetimeIndex:
    """1-е числа месяцев 2020-04 … 2026-08: 77 помесячных оценок HMM."""
    return pd.date_range(ts("2020-04-01"), ts("2026-08-01"), freq="MS")


def check_calendars() -> None:
    cuts = samples()
    got = {
        "P": len(cuts["P"]),
        "P_post": len(cuts["P_post"]),
        "B": len(cuts["B"]),
        "refits": len(refit_dates()),
        "hmm": len(hmm_months()),
    }
    if got != EXPECTED or cuts["P"][-1] != P_LAST:
        raise Breakage(f"календари не совпали с регистрацией: {got}")


def train_end(start: pd.Timestamp) -> pd.Timestamp:
    """Последняя допустимая дата строки обучения перед прогнозом с даты start."""
    return start - pd.Timedelta(days=GAP)


def refit_for(day: pd.Timestamp, refits: pd.DatetimeIndex | None = None) -> pd.Timestamp:
    """Последний перефит Q ≤ day."""
    refits = refit_dates() if refits is None else refits
    eligible = refits[refits <= day]
    if eligible.empty:
        raise Breakage(f"нет перефита для {day.date()}")
    return eligible[-1]


# ════════════════════════════════════════════════════════════════
# Инструменты, жизни, фондирование
# ════════════════════════════════════════════════════════════════


def spot_symbol(perp: str, day: pd.Timestamp) -> str | None:
    """Спотовая пара перпа на день (И3'). None — пары у перпа нет."""
    if perp == "LUNAUSDT":
        return "LUNAUSDT" if day < LUNA_BREAK else None
    if perp == "LUNA2USDT":
        return "LUNAUSDT" if day >= LUNA_BREAK else None
    return PERP_TO_SPOT.get(perp, perp)


def base_of(symbol: str) -> str:
    base = symbol.removesuffix("USDT")
    return base.removeprefix("1000") if symbol in PERP_TO_SPOT else base


def is_excluded(perp: str) -> bool:
    return base_of(perp) in EXCLUDED_BASES or base_of(perp).removesuffix("2") in EXCLUDED_BASES


def live_bars(klines: pd.DataFrame, data_end: pd.Timestamp) -> pd.DataFrame:
    """Живые бары с номером жизни, номером бара в жизни и признаком конца жизни.

    И4: бар живой, если trades > 0 и volume > 0. Пауза больше LIFE_PAUSE дней
    между живыми барами начинает новую жизнь с нулевой историей. Конец жизни
    — последний живой бар, за которым до data_end нет живого бара в течение
    LIFE_PAUSE дней. Если последний бар ближе к концу данных, конец жизни
    неизвестен и концом не считается: обрезка данных — не смерть.
    """
    bars = klines[(klines["trades"] > 0) & (klines["volume"] > 0)]
    bars = bars[bars["date"] <= data_end].sort_values(["symbol", "date"]).copy()
    gap = bars.groupby("symbol")["date"].diff().dt.days
    new_life = gap.isna() | (gap > LIFE_PAUSE)
    bars["life"] = new_life.groupby(bars["symbol"]).cumsum().astype(int)
    bars["bar"] = bars.groupby(["symbol", "life"]).cumcount()
    last = bars.groupby(["symbol", "life"])["date"].transform("max")
    bars["life_end"] = (bars["date"] == last) & (last + pd.Timedelta(days=LIFE_PAUSE) <= data_end)
    return bars.reset_index(drop=True)


@dataclass
class FundingReport:
    off_hour: int  # отметок дальше 60 с от часа
    phantom: int  # начислений в неживые дни
    duplicates: int
    bad_rate: int = 0  # пустых или нечисловых ставок: сутки с ними — NaN


def funding_daily(funding: pd.DataFrame, bars: pd.DataFrame) -> tuple[pd.DataFrame, FundingReport]:
    """Сумма начислений по суткам (символ, дата) только в живые дни.

    calc_time: единица времени определяется построчно, отметка округляется до
    ближайшего часа, дата — пол суток. Так отметка 23:59:59.999 уходит в сутки
    t+1, а не в признак дня t. Отклонение больше 60 с — счётчик, больше 15
    минут — поломка. Одинаковые дубли (символ, calc_time) схлопываются,
    разные — поломка. Начисления в неживые дни отбрасываются как фантомные.
    Пустая или нечисловая ставка не превращается в ноль: сумма её суток —
    NaN (пропуск не заполняется), счётчик bad_rate.
    """
    from .binance_archive import _normalize_epoch

    frame = funding.copy()
    stamp = pd.Series(_normalize_epoch(frame["calc_time"]), index=frame.index)
    rounded = stamp.dt.round("h")
    off = (stamp - rounded).abs()
    if (off > pd.Timedelta(minutes=15)).any():
        raise Breakage("calc_time фондирования дальше 15 минут от часа")
    frame["stamp"] = rounded
    frame["date"] = rounded.dt.floor("D")
    frame["rate"] = pd.to_numeric(frame["last_funding_rate"], errors="coerce")
    dup = frame.duplicated(["symbol", "stamp"], keep=False)
    if dup.any():
        same = frame[dup].groupby(["symbol", "stamp"])["rate"].nunique()
        if (same > 1).any():
            raise Breakage("разные начисления с одной отметкой времени")
    duplicates = int(frame.duplicated(["symbol", "stamp"]).sum())
    frame = frame.drop_duplicates(["symbol", "stamp"])
    frame["bad"] = ~np.isfinite(frame["rate"].to_numpy(dtype=float))
    daily = frame.groupby(["symbol", "date"], as_index=False).agg(
        rate=("rate", "sum"), bad=("bad", "any")
    )
    daily.loc[daily["bad"], "rate"] = np.nan
    daily = daily.drop(columns="bad")
    live = bars[["symbol", "date"]].drop_duplicates()
    merged = daily.merge(live, on=["symbol", "date"], how="inner")
    report = FundingReport(
        off_hour=int((off > pd.Timedelta(seconds=60)).sum()),
        phantom=len(daily) - len(merged),
        duplicates=duplicates,
        bad_rate=int(frame["bad"].sum()),
    )
    return merged.rename(columns={"rate": "f"}), report


# ════════════════════════════════════════════════════════════════
# Фильтр HMM
# ════════════════════════════════════════════════════════════════


def hmm_observations(bars: pd.DataFrame) -> pd.DataFrame:
    """o_t = (ℓ_t, ln σ_14,t) перпа BTCUSDT по живым барам, с HMM_OBS_START."""
    btc = bars[bars["symbol"] == "BTCUSDT"].sort_values("date")
    ell = np.log(btc["close"]).diff()
    sigma = ell.rolling(14, min_periods=14).std()
    with np.errstate(divide="ignore"):
        lsig = np.log(sigma)
    obs = pd.DataFrame({"date": btc["date"].to_numpy(), "ell": ell, "lsig": lsig})
    obs = obs[obs["date"] >= HMM_OBS_START].dropna()
    if not np.isfinite(obs[["ell", "lsig"]].to_numpy(dtype=float)).all():
        raise Breakage("наблюдение HMM не конечно (нулевая σ_14 или битый close BTC)")
    return obs.reset_index(drop=True)


def _log_emission(x: np.ndarray, means: np.ndarray, variances: np.ndarray) -> np.ndarray:
    """log b_k(o_t) диагональной гауссовой эмиссии: (T, K)."""
    diff = x[:, None, :] - means[None, :, :]
    return -0.5 * (np.log(2 * np.pi * variances)[None] + diff**2 / variances[None]).sum(axis=2)


def forward_filter(
    x: np.ndarray, start: np.ndarray, trans: np.ndarray, means: np.ndarray, variances: np.ndarray
) -> tuple[np.ndarray, float]:
    """Прямой проход: α_t ∝ (α_{t−1}A) ⊙ b(o_t), нормировка на каждом шаге.

    Возвращает (T, K) фильтрованных вероятностей и лог-правдоподобие. Ни одна
    строка не зависит от наблюдений после неё.
    """
    log_b = _log_emission(x, means, variances)
    alpha = np.empty_like(log_b)
    loglik = 0.0
    prev = None
    for t in range(len(x)):
        prior = start if prev is None else prev @ trans
        shift = log_b[t].max()
        unnorm = prior * np.exp(log_b[t] - shift)
        total = unnorm.sum()
        alpha[t] = unnorm / total
        loglik += np.log(total) + shift
        prev = alpha[t]
    return alpha, float(loglik)


@dataclass
class HMMFit:
    month: pd.Timestamp
    mean: np.ndarray
    sd: np.ndarray
    start: np.ndarray
    trans: np.ndarray
    means: np.ndarray
    variances: np.ndarray
    order: np.ndarray  # индексы состояний low, mid, high
    loglik: float
    failed: int


def fit_hmm(obs: np.ndarray, month: pd.Timestamp) -> HMMFit:
    """EM по наблюдениям окна оценки, 5 запусков, наибольшее правдоподобие.

    EM идёт в один поток (BLAS и OpenMP: инициализация средних через KMeans
    sklearn): многопоточность давала разницу в 14-м знаке даже при повторе на
    тех же данных (найдено шагом 1), и тогда хэш discovery по обрезанным и по
    полным данным мог бы разойтись.
    """
    from hmmlearn.hmm import GaussianHMM
    from threadpoolctl import threadpool_limits

    mean, sd = obs.mean(axis=0), obs.std(axis=0, ddof=0)
    z = (obs - mean) / sd
    best, failed = None, 0
    for seed in range(5):
        model = GaussianHMM(
            n_components=3, covariance_type="diag", n_iter=500, tol=1e-4, random_state=seed
        )
        try:
            with threadpool_limits(1):
                model.fit(z)
                score = model.score(z)
        except (ValueError, np.linalg.LinAlgError):
            failed += 1
            continue
        if not np.isfinite(score):
            failed += 1
            continue
        if best is None or score > best[0]:
            best = (score, model)
    if best is None:
        raise Breakage(f"все 5 запусков EM HMM упали ({month.date()})")
    score, model = best
    variances = np.array([np.diag(c) for c in model.covars_])
    order = np.argsort(model.means_[:, 1])
    return HMMFit(
        month,
        mean,
        sd,
        model.startprob_,
        model.transmat_,
        model.means_,
        variances,
        order,
        score,
        failed,
    )


def hmm_column(
    obs: pd.DataFrame, months: pd.DatetimeIndex | None = None
) -> tuple[pd.DataFrame, list]:
    """Столбец (date, hmm_mid, hmm_high) с помесячной point-in-time оценкой.

    Оценка месяца m — по наблюдениям с HMM_OBS_START по последний день
    месяца m−1. Дни месяца m фильтруются прямым проходом от начала ряда с
    параметрами месяца m. Строки до первого месяца оценки — NaN.
    """
    months = hmm_months() if months is None else months
    x = obs[["ell", "lsig"]].to_numpy(dtype=float)
    out = pd.DataFrame({"date": obs["date"], "hmm_mid": np.nan, "hmm_high": np.nan})
    fits = []
    for month in months:
        window = (obs["date"] < month).to_numpy()
        in_month = (obs["date"] >= month) & (obs["date"] < month + pd.offsets.MonthBegin(1))
        if not in_month.any():
            continue
        fit = fit_hmm(x[window], month)
        fits.append(fit)
        last = int(np.flatnonzero(in_month.to_numpy())[-1])
        z = (x[: last + 1] - fit.mean) / fit.sd
        alpha, _ = forward_filter(z, fit.start, fit.trans, fit.means, fit.variances)
        alpha = alpha[:, fit.order]
        rows = np.flatnonzero(in_month.to_numpy())
        month_alpha = alpha[rows]
        if not np.isfinite(month_alpha).all() or (np.abs(month_alpha.sum(axis=1) - 1) > 1e-6).any():
            raise Breakage(f"вероятности HMM NaN или в сумме не 1 ({month.date()})")
        out.loc[rows, "hmm_mid"] = month_alpha[:, 1]
        out.loc[rows, "hmm_high"] = month_alpha[:, 2]
    return out, fits


# ════════════════════════════════════════════════════════════════
# Допуск, панель, признаки
# ════════════════════════════════════════════════════════════════


def spot_alive(spot: pd.DataFrame) -> set[tuple[str, pd.Timestamp]]:
    live = spot[(spot["trades"] > 0) & (spot["volume"] > 0)]
    return set(zip(live["symbol"], live["date"], strict=True))


def admission(bars: pd.DataFrame, spot_live: set) -> pd.DataFrame:
    """Строки (символ, дата) с adv_30 и флагами допуска.

    Допуск панели: живой бар t (И4), не последний бар жизни (И2'), живая
    спотовая пара в день t (И3'), база не из исключений, не меньше MIN_BARS
    живых баров жизни по t включительно. adv_30 — среднее quote_volume за 30
    живых баров по t.

    Допуск M_t (медианы rel_30 и mkt_fund_7) — те же правила, но с порогом
    MEDIAN_BARS и БЕЗ И2' (поправка до поиска по аудиту): конец жизни в t
    известен только по барам t+1..t+7, и через медиану он менял бы признаки
    всех монет дня t. Признак дня t — только бары ≤ t.
    """
    frame = bars[["symbol", "date", "life", "bar", "life_end", "quote_volume"]].copy()
    frame["adv_30"] = (
        frame.groupby(["symbol", "life"])["quote_volume"]
        .rolling(30, min_periods=30)
        .mean()
        .reset_index(level=[0, 1], drop=True)
    )
    spot_pairs = [spot_symbol(s, d) for s, d in zip(frame["symbol"], frame["date"], strict=True)]
    frame["spot"] = spot_pairs
    frame["spot_live"] = [
        sp is not None and (sp, d) in spot_live
        for sp, d in zip(spot_pairs, frame["date"], strict=True)
    ]
    frame["excluded"] = frame["symbol"].map(is_excluded)
    past_ok = frame["spot_live"] & ~frame["excluded"] & frame["adv_30"].notna()
    frame["admit_panel"] = past_ok & ~frame["life_end"] & (frame["bar"] + 1 >= MIN_BARS)
    frame["admit_median"] = past_ok & (frame["bar"] + 1 >= MEDIAN_BARS)
    return frame


def top_by_adv(frame: pd.DataFrame, flag: str, n: int) -> pd.DataFrame:
    """n допущенных с наибольшим adv_30 на каждую дату; при равенстве — по символу."""
    admitted = frame[frame[flag]]
    ranked = admitted.sort_values(["date", "adv_30", "symbol"], ascending=[True, False, True])
    top = ranked.groupby("date", sort=False).head(n)[["symbol", "date"]].copy()
    top["rank"] = top.groupby("date").cumcount() + 1
    return top.reset_index(drop=True)


def panels(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """panel_t (топ-15 допущенных), M_t (топ-15 с порогом 61 бар), число допущенных."""
    count = frame[frame["admit_panel"]].groupby("date").size().rename("admitted")
    return {
        "panel": top_by_adv(frame, "admit_panel", PANEL_N),
        "median": top_by_adv(frame, "admit_median", PANEL_N),
        "count": count,
    }


def check_admitted(count: pd.Series, days: pd.DatetimeIndex, label: str) -> None:
    """Поломка, если в какой-то из дней допущено меньше MIN_PANEL перпов."""
    got = count.reindex(days)
    if got.isna().any() or (got < MIN_PANEL).any():
        bad = got[got.isna() | (got < MIN_PANEL)]
        raise Breakage(f"меньше {MIN_PANEL} допущенных ({label}): {bad.head().to_dict()}")


def check_complete(rows: pd.DataFrame, label: str) -> float:
    """Поломка, если строк панели без полного окна признаков больше MAX_BROKEN."""
    share = float((~rows["complete"]).mean()) if len(rows) else 0.0
    if share > MAX_BROKEN:
        raise Breakage(f"строк панели без полного окна ({label}) {share:.2%} > 1%")
    return share


def discovery_start(count: pd.Series) -> pd.Timestamp:
    """Первый день, когда допущено не меньше 15 перпов."""
    enough = count[count >= PANEL_N]
    if enough.empty:
        raise Breakage("ни в один день не допущено 15 перпов")
    return enough.index[0]


def _roll(g, col: str, n: int, how: str = "mean"):
    return getattr(g[col].rolling(n, min_periods=n), how)().reset_index(level=[0, 1], drop=True)


def base_features(bars: pd.DataFrame, f: pd.DataFrame, premium: pd.DataFrame) -> pd.DataFrame:
    """Признаки 1–20 (без BTC, медиан и HMM) по живым барам каждой жизни.

    Все окна кончаются на t включительно и считаются в живых барах жизни.
    Пропуски премии и фондирования не заполняются: признак — NaN.
    """
    x = bars[["symbol", "date", "life", "bar", "high", "low", "close", "quote_volume"]].copy()
    x["tq"] = bars["taker_buy_quote_volume"].to_numpy()
    x = x.merge(f, on=["symbol", "date"], how="left")
    x = x.merge(premium.rename(columns={"close": "prem"}), on=["symbol", "date"], how="left")
    x = x.sort_values(["symbol", "life", "date"]).reset_index(drop=True)
    g = x.groupby(["symbol", "life"], sort=False)
    logc = np.log(x["close"])
    x["ell"] = logc - g["close"].shift(1).pipe(np.log)
    g = x.groupby(["symbol", "life"], sort=False)
    s60 = _roll(g, "ell", 60, "std")
    s10 = _roll(g, "ell", 10, "std")
    out = x[["symbol", "date", "life", "bar"]].copy()
    for n in (1, 3, 7, 14, 30, 60):
        out[f"ret_{n}"] = (logc - np.log(g["close"].shift(n))) / (s60 * np.sqrt(n))
    out["ma_gap_20"] = (logc - np.log(_roll(g, "close", 20))) / s60
    out["dd_60"] = (logc - np.log(_roll(g, "high", 60, "max"))) / s60
    out["vol_ratio"] = np.log(s10 / s60)
    out["range_1"] = np.log(x["high"] / x["low"]) / s60
    out["qv_1"] = np.log(x["quote_volume"] / _roll(g, "quote_volume", 30))
    out["qv_7"] = np.log(_roll(g, "quote_volume", 7) / _roll(g, "quote_volume", 60))
    tb7 = _roll(g, "tq", 7, "sum") / _roll(g, "quote_volume", 7, "sum") - 0.5
    tb60 = _roll(g, "tq", 60, "sum") / _roll(g, "quote_volume", 60, "sum") - 0.5
    out["tb_1"] = x["tq"] / x["quote_volume"] - 0.5
    out["tb_7"] = tb7
    out["tb_dev"] = tb7 - tb60
    f7, f60 = _roll(g, "f", 7), _roll(g, "f", 60)
    out["fund_1"] = 365.0 * x["f"]
    out["fund_7"] = 365.0 * f7
    out["fund_dev"] = 365.0 * (f7 - f60)
    out["prem_1"] = x["prem"]
    out["prem_dev"] = _roll(g, "prem", 7) - _roll(g, "prem", 60)
    out["s60"] = s60
    out["lr30"] = logc - np.log(g["close"].shift(30))
    return out


def full_features(
    base: pd.DataFrame, median_members: pd.DataFrame, hmm: pd.DataFrame
) -> pd.DataFrame:
    """Признаки 21–26: BTC, медианы по M_t и HMM. Порядок колонок — FEATURES."""
    out = base.copy()
    btc = out[out["symbol"] == "BTCUSDT"][["date", "ret_7", "ret_30"]]
    out = out.merge(
        btc.rename(columns={"ret_7": "btc_ret_7", "ret_30": "btc_ret_30"}), on="date", how="left"
    )
    med = median_members.merge(out[["symbol", "date", "lr30", "fund_7"]], on=["symbol", "date"])
    med = med.groupby("date").agg(med_lr30=("lr30", "median"), mkt_fund_7=("fund_7", "median"))
    out = out.merge(med, left_on="date", right_index=True, how="left")
    out["rel_30"] = (out["lr30"] - out["med_lr30"]) / (out["s60"] * np.sqrt(30))
    out = out.merge(hmm, on="date", how="left")
    keep = ["symbol", "date", "life", "bar", *FEATURES]
    return out[keep].sort_values(["symbol", "life", "date"]).reset_index(drop=True)


def complete_window(features: pd.DataFrame, window: int = WINDOW) -> pd.Series:
    """Все 26 признаков конечны в каждом из последних window живых баров жизни."""
    finite = np.isfinite(features[list(FEATURES)].to_numpy(dtype=float)).all(axis=1)
    run = pd.Series(finite.astype(int), index=features.index)
    g = run.groupby([features["symbol"], features["life"]], sort=False)
    total = g.rolling(window, min_periods=window).sum().reset_index(level=[0, 1], drop=True)
    return (total == window).reindex(features.index).fillna(False)


# ════════════════════════════════════════════════════════════════
# Метка и доходность удержания (не вызываются шагом 1 для P)
# ════════════════════════════════════════════════════════════════


def forward_close(
    bars: pd.DataFrame, data_end: pd.Timestamp, horizon: int = HORIZON
) -> pd.DataFrame:
    """Цена выхода через horizon дней по правилам метки.

    C_{t+h} — close живого бара t+h; при пропуске внутри жизни — последний
    живой close ≤ t+h (счётчик gap); при конце жизни d* ≤ t+h — C_{d*} и флаг
    delisted, в том числе при d* = t+h ровно: позицию закрывает конец жизни,
    со спредом делистинга (поправка до поиска по аудиту). Цена выхода
    известна, если t+h ≤ data_end или жизнь кончилась; иначе NaN. Так метка
    строки не зависит от того, обрезаны ли данные после t+h.
    """
    b = bars[["symbol", "life", "date", "close", "life_end"]].sort_values(["symbol", "date"])
    end = np.datetime64(data_end.tz_convert(None), "ns")
    rows = []
    for (_, _life), grp in b.groupby(["symbol", "life"], sort=False):
        dates = grp["date"].dt.tz_convert(None).to_numpy()
        closes = grp["close"].to_numpy(dtype=float)
        ended = bool(grp["life_end"].iloc[-1])
        target = dates + np.timedelta64(horizon, "D")
        idx = np.searchsorted(dates, target, side="right") - 1
        exit_close = closes[idx]
        exact = dates[idx] == target
        valid = (target <= end) | ended
        delisted = (target >= dates[-1]) & ended
        rows.append(
            pd.DataFrame(
                {
                    "symbol": grp["symbol"].to_numpy(),
                    "date": grp["date"].to_numpy(),
                    "exit_close": np.where(valid, exit_close, np.nan),
                    "exit_date": np.where(valid, dates[idx], np.datetime64("NaT")),
                    "gap": valid & ~exact & ~delisted,
                    "delisted": delisted,
                }
            )
        )
    out = pd.concat(rows, ignore_index=True)
    out["exit_date"] = pd.to_datetime(out["exit_date"], utc=True)
    return out


def labels(
    bars: pd.DataFrame, last_label_day: pd.Timestamp, data_end: pd.Timestamp
) -> pd.DataFrame:
    """y = 1[C_{t+7} > C_t]; только строки, чья метка кончается ≤ last_label_day."""
    fwd = forward_close(bars, data_end)
    fwd = fwd.merge(bars[["symbol", "date", "close"]], on=["symbol", "date"])
    fwd = fwd[fwd["exit_date"] <= last_label_day]
    fwd["y"] = (fwd["exit_close"] > fwd["close"]).astype(int)
    return fwd[["symbol", "date", "y", "exit_date", "gap", "delisted"]]


# ════════════════════════════════════════════════════════════════
# Строки обучения и фолды
# ════════════════════════════════════════════════════════════════


def training_rows(
    rows: pd.DataFrame, first: pd.Timestamp, predict_start: pd.Timestamp
) -> pd.DataFrame:
    """Строки обучения: дата в [first, S − 15] и метка кончается не позже S − 8."""
    end = train_end(predict_start)
    sel = (rows["date"] >= first) & (rows["date"] <= end)
    sel &= rows["exit_date"] <= predict_start - pd.Timedelta(days=GAP - HORIZON)
    return rows[sel]


def fold_rows(
    rows: pd.DataFrame, first: pd.Timestamp
) -> list[tuple[str, pd.DataFrame, pd.DataFrame]]:
    out = []
    for name, start, end in FOLDS:
        train = training_rows(rows, first, start)
        valid = rows[(rows["date"] >= start) & (rows["date"] <= end)]
        if train.empty or valid.empty:
            raise Breakage(f"пустой фолд {name}")
        out.append((name, train, valid))
    return out


# ════════════════════════════════════════════════════════════════
# Канонический хэш discovery
# ════════════════════════════════════════════════════════════════


def canonical_csv(frame: pd.DataFrame, columns: list[str]) -> bytes:
    """CSV с форматом '%.10g', LF, сортировкой по (дата, символ)."""
    keys = [c for c in ("date", "symbol") if c in frame.columns]
    data = frame[columns].sort_values(keys).copy()
    if "date" in data.columns:
        data["date"] = data["date"].dt.strftime("%Y-%m-%d")
    buf = io.StringIO()
    data.to_csv(buf, index=False, float_format="%.10g", lineterminator="\n")
    return buf.getvalue().encode()


def discovery_hash(
    features: pd.DataFrame,
    panel: pd.DataFrame,
    disc_rows: pd.DataFrame,
    hmm_obs: pd.DataFrame,
) -> str:
    """sha256 канонического discovery: признаки ВСЕХ живых баров монет discovery
    за 2020-04-24 .. 2021-12-24 (в том числе дней до допуска и вне топ-15: они
    входят в окна LSTM — поправка до поиска по аудиту), метки и роль строки в
    фолдах, состав panel_t по датам, наблюдения HMM."""
    pan = panel[(panel["date"] >= HASH_FIRST) & (panel["date"] <= DISC_LAST_ROW)]
    window = (features["date"] >= HASH_FIRST) & (features["date"] <= DISC_LAST_ROW)
    feats = features[window & features["symbol"].isin(set(disc_rows["symbol"]))]
    lab = disc_rows[["symbol", "date", "y", "role"]]
    obs = hmm_obs[hmm_obs["date"] <= DISC_END]
    digest = hashlib.sha256()
    digest.update(canonical_csv(feats, ["date", "symbol", *FEATURES]))
    digest.update(canonical_csv(lab, ["date", "symbol", "y", "role"]))
    digest.update(canonical_csv(pan, ["date", "symbol"]))
    digest.update(canonical_csv(obs, ["date", "ell", "lsig"]))
    return digest.hexdigest()


# ════════════════════════════════════════════════════════════════
# Сборка набора данных
# ════════════════════════════════════════════════════════════════


@dataclass
class Dataset:
    bars: pd.DataFrame
    features: pd.DataFrame  # все живые бары: признаки и полнота окна
    frame: pd.DataFrame  # допуск и adv_30
    panel: pd.DataFrame
    median: pd.DataFrame
    count: pd.Series
    hmm_obs: pd.DataFrame
    hmm_fits: list
    funding: FundingReport
    f: pd.DataFrame
    data_end: pd.Timestamp
    premium: pd.DataFrame  # (symbol, date, close) премии


def read_inputs(data_end: pd.Timestamp) -> dict[str, pd.DataFrame]:
    """Файлы попытки, обрезанные по data_end при чтении."""
    end = data_end.tz_convert(None) if data_end.tzinfo else data_end
    filt = [("date", "<=", pd.Timestamp(end, tz=UTC))]
    from .binance_archive import _normalize_epoch

    klines = pd.read_parquet(KLINES, filters=filt)
    premium = pd.read_parquet(PREMIUM, filters=filt)
    funding = pd.read_parquet(FUNDING)
    day = _normalize_epoch(funding["calc_time"]).round("h").floor("D")
    funding = funding[np.asarray(day <= pd.Timestamp(end, tz=UTC))]
    spot = pd.read_parquet(
        SPOT_PANEL,
        columns=["symbol", "date", "high", "low", "close", "volume", "quote_volume", "trades"],
    )
    spot = spot[spot["date"] <= pd.Timestamp(end, tz=UTC)]
    return {"klines": klines, "premium": premium, "funding": funding, "spot": spot}


def build_dataset(inputs: dict[str, pd.DataFrame], data_end: pd.Timestamp) -> Dataset:
    """Весь контракт данных по входам, обрезанным по data_end."""
    if (inputs["klines"]["date"] > data_end).any():
        raise Breakage("бар позже конца данных в кадре")
    bars = live_bars(inputs["klines"], data_end)
    f, report = funding_daily(inputs["funding"], bars)
    premium = inputs["premium"][["symbol", "date", "close"]]
    frame = admission(bars, spot_alive(inputs["spot"]))
    pans = panels(frame)
    obs = hmm_observations(bars)
    hmm, fits = hmm_column(obs, hmm_months()[hmm_months() <= data_end])
    base = base_features(bars, f, premium)
    feats = full_features(base, pans["median"], hmm)
    feats["complete"] = complete_window(feats)
    return Dataset(
        bars,
        feats,
        frame,
        pans["panel"],
        pans["median"],
        pans["count"],
        obs,
        fits,
        report,
        f,
        data_end,
        premium,
    )


def discovery_dataset(
    inputs: dict[str, pd.DataFrame] | None = None,
) -> tuple[Dataset, pd.DataFrame, list, str]:
    """Набор поиска: данные, обрезанные по 2021-12-31 при чтении; строки
    discovery, фолды и хэш. Один путь для поиска и для сверки шага 1.

    Бар, премия или спотовая строка позже 2021-12-31 в кадре — поломка; метка
    позже — поломка в discovery_rows; меньше 10 допущенных в день discovery
    или больше 1% строк панели без полного окна — поломка.
    """
    inputs = read_inputs(DISC_END) if inputs is None else inputs
    from .binance_archive import _normalize_epoch

    for key in ("klines", "premium", "spot"):
        if (inputs[key]["date"] > DISC_END).any():
            raise Breakage(f"в кадре поиска есть {key} позже 2021-12-31")
    fund_day = _normalize_epoch(inputs["funding"]["calc_time"]).round("h").floor("D")
    if np.asarray(fund_day > DISC_END).any():
        raise Breakage("в кадре поиска есть фондирование позже 2021-12-31")
    ds = build_dataset(inputs, DISC_END)
    start = discovery_start(ds.count)
    if start != DISC_FIRST:
        raise Breakage(f"начало discovery {start.date()} не равно зарегистрированному")
    check_admitted(ds.count, pd.date_range(DISC_FIRST, DISC_LAST_ROW, freq="D"), "discovery")
    check_complete(panel_rows(ds, DISC_FIRST, DISC_LAST_ROW), "discovery")
    rows = discovery_rows(ds)
    folds = fold_rows(rows, DISC_FIRST)
    data_sha = discovery_hash(ds.features, ds.panel, rows, ds.hmm_obs)
    return ds, rows, folds, data_sha


def panel_rows(ds: Dataset, first: pd.Timestamp, last: pd.Timestamp) -> pd.DataFrame:
    """Строки panel_t с признаками за [first, last] и счётчиком неполных окон."""
    pan = ds.panel[(ds.panel["date"] >= first) & (ds.panel["date"] <= last)]
    rows = pan.merge(ds.features, on=["symbol", "date"], how="left")
    rows["complete"] = rows["complete"].fillna(False).astype(bool)
    return rows


def discovery_rows(ds: Dataset) -> pd.DataFrame:
    """Строки discovery с меткой и ролью в фолдах (train-k / valid-k кодами)."""
    rows = panel_rows(ds, DISC_FIRST, DISC_LAST_ROW)
    rows = rows[rows["complete"]]
    lab = labels(ds.bars, DISC_END, ds.data_end)
    rows = rows.merge(lab, on=["symbol", "date"], how="inner")
    if (rows["exit_date"] > DISC_END).any() or (rows["date"] > DISC_LAST_ROW).any():
        raise Breakage("метка или бар discovery позже 2021-12-31")
    role = pd.Series("", index=rows.index)
    for k, (_, start, end) in enumerate(FOLDS, 1):
        tr = training_rows(rows, DISC_FIRST, start).index
        va = rows[(rows["date"] >= start) & (rows["date"] <= end)].index
        role.loc[tr] += f"t{k}"
        role.loc[va] += f"v{k}"
    rows["role"] = role
    return rows.reset_index(drop=True)


# ════════════════════════════════════════════════════════════════
# Модели
# ════════════════════════════════════════════════════════════════


@dataclass
class Scaler:
    mean: np.ndarray
    sd: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> Scaler:
        sd = x.std(axis=0, ddof=0)
        return cls(x.mean(axis=0), np.where(sd > 0, sd, 1.0))

    def transform(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / self.sd, -CLIP, CLIP)


def suggest(trial, name: str) -> dict:
    """Параметры испытания Optuna по пространству SPACES и правилу типов."""
    params = {}
    for key, spec in SPACES[name].items():
        if isinstance(spec, list):
            params[key] = trial.suggest_categorical(key, spec)
        elif all(isinstance(v, int) for v in spec):
            params[key] = trial.suggest_int(key, spec[0], spec[1])
        else:
            params[key] = trial.suggest_float(
                key, float(spec[0]), float(spec[1]), log=key in LOG_SCALE
            )
    return params


def make_tree(name: str, params: dict):
    if name == "xgb":
        from xgboost import XGBClassifier

        return XGBClassifier(
            objective="binary:logistic", eval_metric="logloss", tree_method="hist",
            n_jobs=THREADS, random_state=SEED, **params,
        )  # fmt: skip
    if name == "lgb":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            objective="binary", subsample_freq=1, deterministic=True, force_row_wise=True,
            n_jobs=THREADS, random_state=SEED, verbosity=-1, **params,
        )  # fmt: skip
    if name == "catboost":
        from catboost import CatBoostClassifier

        return CatBoostClassifier(
            loss_function="Logloss", bootstrap_type="Bayesian", thread_count=THREADS,
            random_seed=SEED, allow_writing_files=False, verbose=False, **params,
        )  # fmt: skip
    if name == "logreg":
        from sklearn.linear_model import LogisticRegression

        l1 = params["penalty"] == "l1"
        return LogisticRegression(
            C=params["C"], l1_ratio=1.0 if l1 else 0.0, solver="liblinear" if l1 else "lbfgs",
            max_iter=1000, tol=1e-4, random_state=SEED,
        )  # fmt: skip
    raise ValueError(name)


def _torch():
    import torch
    from torch import nn

    return torch, nn


def crypto_lstm(n_features: int, hidden_size: int, num_layers: int, dropout: float, heads: int):
    """Копия CryptoLSTM Django-этапа с двумя логитами (lstm_model.py, строки 24–66)."""
    _, nn = _torch()

    class CryptoLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=n_features, hidden_size=hidden_size, num_layers=num_layers,
                batch_first=True, dropout=dropout if num_layers > 1 else 0.0, bidirectional=True,
            )  # fmt: skip
            embed = hidden_size * 2
            n_heads = heads if embed % heads == 0 else 1
            self.attention = nn.MultiheadAttention(
                embed_dim=embed, num_heads=n_heads, batch_first=True, dropout=dropout
            )
            self.norm = nn.LayerNorm(embed)
            self.head = nn.Sequential(
                nn.Linear(embed, embed // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(embed // 2, 2),
            )

        def forward(self, x):
            out, _ = self.lstm(x)
            att, _ = self.attention(out, out, out)
            h = self.norm(att + out)
            return self.head(h.mean(dim=1))

    return CryptoLSTM()


class LSTMModel:
    """Обучение CryptoLSTM: CrossEntropy, Adam, батч 512, до 25 эпох, остановка
    после 5 эпох без улучшения потерь обучения больше 1e-4, веса последней эпохи."""

    EPOCHS = 25
    PATIENCE = 5
    BATCH = 512

    def __init__(self, params: dict, log=None):
        self.params = params
        self.log = log
        self.net = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> LSTMModel:
        torch, nn = _torch()
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        torch.set_num_threads(THREADS)
        torch.use_deterministic_algorithms(True)
        p = self.params
        self.net = crypto_lstm(
            x.shape[2], p["hidden_size"], p["num_layers"], p["dropout"], p["attention_heads"]
        )
        opt = torch.optim.Adam(self.net.parameters(), lr=p["lr"])
        loss_fn = nn.CrossEntropyLoss()
        xt = torch.from_numpy(x.astype(np.float32))
        yt = torch.from_numpy(y.astype(np.int64))
        gen = torch.Generator().manual_seed(SEED)
        best, stale = np.inf, 0
        for epoch in range(self.EPOCHS):
            self.net.train()
            order = torch.randperm(len(xt), generator=gen)
            total = 0.0
            for i in range(0, len(xt), self.BATCH):
                idx = order[i : i + self.BATCH]
                opt.zero_grad()
                loss = loss_fn(self.net(xt[idx]), yt[idx])
                loss.backward()
                opt.step()
                total += float(loss.detach()) * len(idx)
            mean = total / len(xt)
            if not np.isfinite(mean):
                raise Breakage("NaN в потерях LSTM")
            if self.log:
                self.log(epoch + 1, mean)
            if mean < best - 1e-4:
                best, stale = mean, 0
            else:
                stale += 1
                if stale >= self.PATIENCE:
                    break
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        torch, _ = _torch()
        self.net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(x), 4096):
                logits = self.net(torch.from_numpy(x[i : i + 4096].astype(np.float32)))
                out.append(torch.softmax(logits, dim=1)[:, 1].numpy())
        return np.concatenate(out).astype(float)


class Windows:
    """Окна LSTM: для строки (символ, дата) — последние L живых баров той же жизни."""

    def __init__(self, features: pd.DataFrame):
        ordered = features.sort_values(["symbol", "life", "date"]).reset_index(drop=True)
        self.values = ordered[list(FEATURES)].to_numpy(dtype=np.float64)
        self.pos = pd.Series(
            np.arange(len(ordered)), index=pd.MultiIndex.from_frame(ordered[["symbol", "date"]])
        )
        self.bar = ordered["bar"].to_numpy()

    def build(self, rows: pd.DataFrame, length: int, scaler: Scaler) -> np.ndarray:
        idx = self.pos.reindex(pd.MultiIndex.from_frame(rows[["symbol", "date"]])).to_numpy()
        if np.isnan(idx.astype(float)).any():
            raise Breakage("строка без окна признаков")
        idx = idx.astype(int)
        if (self.bar[idx] + 1 < length).any():
            raise Breakage("окно LSTM заходит за начало жизни")
        steps = idx[:, None] - np.arange(length - 1, -1, -1)[None, :]
        return scaler.transform(self.values[steps])


def fit_predict(
    name: str,
    params: dict,
    train: pd.DataFrame,
    targets: list[pd.DataFrame],
    windows: Windows | None = None,
    log=None,
    columns: tuple[str, ...] = FEATURES,
) -> tuple[list[np.ndarray], object, Scaler]:
    """Обучить модель на train (стандартизация по строкам обучения, обрезка ±5)
    и вернуть вероятности y = 1 для каждого кадра targets.

    columns — подмножество признаков только для ablation во вскрытии модели;
    у LSTM всегда все 26.
    """
    cols = list(FEATURES) if name == "lstm" else list(columns)
    x_train = train[cols].to_numpy(dtype=float)
    scaler = Scaler.fit(x_train)
    y = train["y"].to_numpy(dtype=int)
    if name == "lstm":
        length = params["seq_len"]
        model = LSTMModel(params, log).fit(windows.build(train, length, scaler), y)
        probs = [model.predict_proba(windows.build(t, length, scaler)) for t in targets]
    else:
        from threadpoolctl import threadpool_limits

        # LogReg (lbfgs) опирается на BLAS: один поток ради побитовой повторяемости.
        # Деревья управляют своими потоками сами, на них ограничение не влияет.
        with threadpool_limits(1, user_api="blas"):
            model = make_tree(name, params).fit(scaler.transform(x_train), y)
            probs = [
                model.predict_proba(scaler.transform(t[cols].to_numpy(dtype=float)))[:, 1]
                for t in targets
            ]
    for p in probs:
        if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
            raise Breakage(f"прогноз {name} NaN или вне [0, 1]")
    return probs, model, scaler


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def auc(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


# ════════════════════════════════════════════════════════════════
# Книга: позиции, издержки, ряды D
# ════════════════════════════════════════════════════════════════


def exposure(p: np.ndarray, pi: float, kappa: float) -> np.ndarray:
    """w = clip((p − π)/κ, −1, 1)."""
    return np.clip((p - pi) / kappa, -1.0, 1.0)


def sleeve(sigma: np.ndarray) -> np.ndarray:
    """v = min(2.5%/σ̂_30, 1)/10."""
    return np.minimum(SIGMA_REF / sigma, 1.0) / BASKET_N


def spot_costs(spot: pd.DataFrame) -> pd.DataFrame:
    """Параметры издержек по спотовой строке: adv_30, range, rvol_30, спред по модели.

    adv_30 при истории спотовой пары короче 30 баров — среднее по имеющимся
    барам (поправка шага 1: перп BLURUSDT попал в корзину раньше, чем его
    спотовой паре исполнилось 30 дней); adv_bars — сколько баров вошло.
    """
    s = spot.sort_values(["symbol", "date"]).copy()
    g = s.groupby("symbol", sort=False)
    s["adv_30"] = g["quote_volume"].transform(lambda v: v.rolling(30, min_periods=1).mean())
    s["adv_bars"] = g["quote_volume"].transform(lambda v: v.rolling(30, min_periods=1).count())
    s["range"] = (s["high"] - s["low"]) / s["close"]
    ret = np.log(s["close"]).groupby(s["symbol"]).diff()
    s["rvol_30"] = ret.groupby(s["symbol"]).transform(lambda v: v.rolling(30, min_periods=15).std())
    s["spread"] = ev.spread_estimate(s)
    return s[["symbol", "date", "adv_30", "adv_bars", "range", "rvol_30", "spread"]].rename(
        columns={"symbol": "spot"}
    )


def sigma30(bars: pd.DataFrame) -> pd.DataFrame:
    """σ̂ — sd 30 дневных лог-доходностей перпа по t в живых барах жизни."""
    b = bars[["symbol", "life", "date", "close"]].sort_values(["symbol", "life", "date"])
    ell = np.log(b["close"]).groupby([b["symbol"], b["life"]]).diff()
    sig = ell.groupby([b["symbol"], b["life"]]).transform(
        lambda v: v.rolling(30, min_periods=30).std()
    )
    return pd.DataFrame({"symbol": b["symbol"], "date": b["date"], "sigma": sig})


def cost_table(rows: pd.DataFrame, spot_cost: pd.DataFrame, strict: bool = True) -> dict:
    """(date, perp) -> (spread, rvol, adv) по спотовой строке той же монеты.

    strict — строка без спотовых параметров есть поломка; иначе она просто
    не попадает в таблицу (выход платит по последним известным параметрам).
    """
    pairs = rows[["symbol", "date"]].drop_duplicates().copy()
    pairs["spot"] = [spot_symbol(s, d) for s, d in zip(pairs["symbol"], pairs["date"], strict=True)]
    merged = pairs.merge(spot_cost, on=["spot", "date"], how="left")
    if merged["spread"].isna().any():
        if strict:
            missing = merged[merged["spread"].isna()][["symbol", "date"]].head().to_dict("records")
            raise Breakage(f"нет спотовых параметров издержек: {missing}")
        merged = merged[merged["spread"].notna()]
    return {
        (d, s): (sp, rv, adv)
        for s, d, sp, rv, adv in zip(
            merged["symbol"], merged["date"], merged["spread"], merged["rvol_30"],
            merged["adv_30"], strict=True,
        )
    }  # fmt: skip


def book_cost_params(basket: pd.DataFrame, spot_cost: pd.DataFrame) -> dict:
    """Параметры издержек книги: строки корзины (обязательно) и даты выхода t+7.

    Монета, покидающая корзину в понедельник t+7, торгует по close t+7 и
    платит по спотовой строке этой даты, как в попытке 35 (поправка до поиска
    по аудиту: раньше таблица строилась только по строкам корзины, и выход
    оплачивался по параметрам t). Последняя неделя закрывается по close
    2026-08-31 — тоже по параметрам этой даты. Нет спотовой строки на дату
    выхода — по последним известным.
    """
    params = cost_table(basket, spot_cost)
    exits = basket[["symbol", "date"]].assign(date=basket["date"] + pd.Timedelta(days=HORIZON))
    return {**cost_table(exits, spot_cost, strict=False), **params}


def unit_cost(spread: float, rvol: float, adv: float, position: float) -> dict:
    """Стоимость единицы объёма сделки перпа по статьям (соглашение проекта)."""
    rvol = rvol if np.isfinite(rvol) else ev.DEFAULT_RVOL
    adv = adv if np.isfinite(adv) else 1.0
    slip = ev.SLIPPAGE_K * rvol * np.sqrt(min(position / max(adv, 1.0), ev.MAX_PARTICIPATION))
    return {"fee": FEE_PERP, "spread": spread / 2.0, "slippage": slip}


def static_benchmark(book: pd.DataFrame) -> pd.Series:
    """ŵ_i = Σ v w / Σ v по понедельникам P, где монета в корзине; монеты,
    бывшие в корзине меньше 26 недель, получают общий ŵ всех таких монет."""
    basket = book[book["in_basket"]]
    weeks = basket.groupby("symbol")["date"].nunique()
    num = (basket["v"] * basket["w"]).groupby(basket["symbol"]).sum()
    den = basket["v"].groupby(basket["symbol"]).sum()
    w_hat = num / den
    short = weeks[weeks < POOL_WEEKS].index
    if len(short):
        pooled = num[short].sum() / den[short].sum()
        w_hat[short] = pooled
    return w_hat


def fast_benchmark(panel_w: pd.DataFrame) -> pd.Series:
    """b_it = среднее w_is по понедельникам s ∈ [t − 13 недель, t − 1 неделя]
    календаря P, где i ∈ panel_s и прогноз есть (w конечно); таких меньше 8 —
    NaN, и вызывающий подставляет ŵ_i. b_it известен в момент t.

    Окно календарное, как в синтетике мощности (поправка до поиска по аудиту):
    монета, выпавшая из панели и вернувшаяся, не тянет w годичной давности.
    Строки без прогноза в среднее не входят.
    """
    out = {}
    span = pd.Timedelta(weeks=FAST_WINDOW).value
    for sym, grp in panel_w.sort_values("date").groupby("symbol"):
        ns = pd.DatetimeIndex(grp["date"]).asi8
        w = grp["w"].to_numpy(dtype=float)
        have = np.isfinite(w)
        for day, now in zip(grp["date"], ns, strict=True):
            past = (ns >= now - span) & (ns < now) & have
            out[(sym, day)] = w[past].mean() if past.sum() >= FAST_MIN else np.nan
    series = pd.Series(out, dtype=float)
    series.index = pd.MultiIndex.from_tuples(series.index, names=["symbol", "date"])
    return series


def _charge(book: dict, rates: dict, volume: float) -> None:
    for item, rate in rates.items():
        book[item] += rate * volume


def run_book(
    book: pd.DataFrame, cost_params: dict, calendar: pd.DatetimeIndex, capital: float = CAPITAL
) -> pd.DataFrame:
    """Недельный ряд книги по строкам корзины (как `trend_timing.run_series`).

    book — строки (symbol, date) корзины K_t: v, w, R (цена), r (R − Φ),
    delisted, base_w (эталон ŵ_i), base_fast (эталон D_fast). cost_params —
    (date, symbol) -> (spread, rvol, adv) по спотовой строке. Объём сделки —
    |цель − дрейф|; дрейф — позиция прошлой недели после движения цены R
    (фондирование — денежный поток, а не позиция). Выбывающая монета платит
    по параметрам даты t, если они есть, иначе — по последним известным.
    Делистинг: закрытие по последнему живому close с обычными издержками плюс
    утроенный спред на стоимость позиции при входе. Позиции последней недели
    закрываются в ней же (close 2026-08-31, параметры этой даты, если есть).

    Поломки книги (регистрация): дубль (symbol, date); неделя календаря без
    строк; Σ|N| > C·(1 + 1e-9) или позиция монеты больше 0.1·C; недельный
    убыток книги больше 50% C; NaN в посчитанной неделе.
    """
    if book.duplicated(["symbol", "date"]).any():
        raise Breakage("дубль (symbol, date) в книге")
    by_date = {d: g.to_dict("records") for d, g in book.groupby("date")}
    missing = [t for t in calendar if t not in by_date]
    if missing:
        raise Breakage(f"неделя без строк корзины: {missing[0].date()}")
    state: dict[str, dict] = {}
    records = []
    for t in calendar:
        rows = by_date[t]
        gross_n = sum(r["v"] * abs(r["w"]) for r in rows)
        if gross_n > 1.0 + 1e-9 or any(r["v"] * abs(r["w"]) > 1.0 / BASKET_N + 1e-12 for r in rows):
            raise Breakage(f"Σ|N| > C или позиция больше 0.1·C ({t.date()}: {gross_n:.6f})")
        costs = {"fee": 0.0, "spread": 0.0, "slippage": 0.0, "delisting": 0.0}
        goals = {r["symbol"]: capital * r["v"] * r["w"] for r in rows}
        traded = 0.0
        for symbol in sorted(set(state) | set(goals)):
            held = state.get(symbol, {"value": 0.0, "params": None})
            params = cost_params.get((t, symbol), held["params"])
            goal = goals.get(symbol, 0.0)
            volume = abs(goal - held["value"])
            if volume > 0:
                _charge(costs, unit_cost(*params, max(abs(goal), abs(held["value"]))), volume)
                traded += volume
        state = {}
        gross = fast = 0.0
        for r in rows:
            params = cost_params[(t, r["symbol"])]
            gross += r["v"] * (r["w"] - r["base_w"]) * r["r"]
            fast += r["v"] * (r["w"] - r["base_fast"]) * r["r"]
            goal = goals[r["symbol"]]
            value = goal * (1.0 + r["R"])
            if r["delisted"] and goal != 0:
                _charge(costs, unit_cost(*params, abs(goal)), abs(value))
                costs["delisting"] += ev.DELISTING_SPREAD_MULTIPLIER * params[0] * abs(goal)
                traded += abs(value)
                value = 0.0
            if value != 0:
                state[r["symbol"]] = {"value": value, "params": params}
        if t == calendar[-1]:
            close_day = t + pd.Timedelta(days=HORIZON)
            for symbol, held in state.items():
                params = cost_params.get((close_day, symbol), held["params"])
                _charge(costs, unit_cost(*params, abs(held["value"])), abs(held["value"]))
                traded += abs(held["value"])
            state = {}
        total = sum(costs.values()) / capital
        book_pnl = sum(r["v"] * r["w"] * r["r"] for r in rows) - total
        if book_pnl < -0.5:
            raise Breakage(f"недельный убыток книги больше 50% C ({t.date()}: {book_pnl:.2%})")
        records.append(
            {
                "date": t,
                "n": len(rows),
                "D": gross - total,
                "D_gross": gross,
                "D_fast": fast - total,
                **{k: v / capital for k, v in costs.items()},
                "turnover": traded / capital,
                "exposure": sum(r["v"] * r["w"] for r in rows),
                "gross_exposure": sum(r["v"] * abs(r["w"]) for r in rows),
                "strategy": book_pnl,
                "benchmark": sum(r["v"] * r["base_w"] * r["r"] for r in rows),
            }
        )
    out = pd.DataFrame(records).set_index("date")
    if out[["D", "D_gross", "D_fast"]].isna().any().any():
        raise Breakage("NaN в посчитанной неделе D")
    return out


def holding_returns(
    bars: pd.DataFrame,
    f: pd.DataFrame,
    rows: pd.DataFrame,
    data_end: pd.Timestamp,
    premium: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """R, Φ и r = R − Φ для строк (symbol, date) удержания на 7 дней.

    R = C_exit/C_t − 1 по правилам метки (конец жизни — C_{d*}; пропуск —
    последний живой close ≤ t+7). Φ = Σ_{d=t+1..exit} f_d·C_{d−1}/C_t по живым
    дням; C_{d−1} — последний живой close ≤ d−1. Живой день без начисления
    считается (missing_funding), начисление не выдумывается; живой день без
    бара премии — тоже (missing_premium, поломка регистрации при > 1%).
    """
    fwd = forward_close(bars, data_end).set_index(["symbol", "date"])
    closes = {s: g.set_index("date")["close"] for s, g in bars.groupby("symbol")}
    fmap = f.set_index(["symbol", "date"])["f"]
    prem = set() if premium is None else set(zip(premium["symbol"], premium["date"], strict=True))
    out = []
    for row in rows[["symbol", "date"]].itertuples(index=False):
        info = fwd.loc[(row.symbol, row.date)]
        c = closes[row.symbol]
        c0 = c[row.date]
        held = c[(c.index > row.date) & (c.index <= info["exit_date"])]
        phi, missing, no_prem = 0.0, 0, 0
        prev = c0
        for day, close in held.items():
            rate = fmap.get((row.symbol, day))
            if rate is None or not np.isfinite(rate):
                missing += 1
            else:
                phi += rate * prev / c0
            if premium is not None and (row.symbol, day) not in prem:
                no_prem += 1
            prev = close
        big_r = info["exit_close"] / c0 - 1.0
        out.append(
            {
                "symbol": row.symbol,
                "date": row.date,
                "R": big_r,
                "phi": phi,
                "r": big_r - phi,
                "delisted": bool(info["delisted"]),
                "gap": bool(info["gap"]),
                "held_days": len(held),
                "missing_funding": missing,
                "missing_premium": no_prem,
            }
        )
    return pd.DataFrame(out)


# ════════════════════════════════════════════════════════════════
# Вердикт
# ════════════════════════════════════════════════════════════════


def t_rule(series: pd.Series) -> float:
    return ec.verdict_t(series)


def classify(d: pd.Series, d_gross: pd.Series, d_post: pd.Series, d_fast: pd.Series) -> dict:
    """Исход сверху вниз: 1, 2а, 2б, 3, 4, 5."""
    thr = threshold()
    t1, tg, t2, t3 = t_rule(d), t_rule(d_gross), t_rule(d_post), t_rule(d_fast)
    c1 = np.isfinite(t1) and t1 > thr
    c2 = np.isfinite(t2) and t2 > C2_T
    c3 = np.isfinite(t3) and t3 > C3_T
    if c1 and c2 and c3:
        outcome = "1"
    elif c1 and not c2:
        outcome = "2а"
    elif c1 and c2 and not c3:
        outcome = "2б"
    elif not c1 and np.isfinite(tg) and tg > thr:
        outcome = "3"
    elif np.isfinite(t1) and 1.0 < t1 <= thr:
        outcome = "4"
    else:
        outcome = "5"
    return {
        "t": t1,
        "t_gross": tg,
        "t_post": t2,
        "t_fast": t3,
        "C1": c1,
        "C2": c2,
        "C3": c3,
        "outcome": outcome,
    }


def sharpe_band(d: pd.Series) -> dict:
    """Годовой Sharpe и границы: среднее ± z·se_rule, se_rule = max(обычная, HAC-8)."""
    x = pd.Series(d).dropna()
    n = len(x)
    sd = x.std(ddof=1)
    se_plain = sd / np.sqrt(n)
    t_hac = ec.hac_tstat(x)
    se_hac = abs(x.mean() / t_hac) if np.isfinite(t_hac) and t_hac != 0 else se_plain
    se = max(se_plain, se_hac)
    scale = np.sqrt(52) / sd
    mean = x.mean()
    return {
        "sharpe": mean * scale,
        "lo95": (mean - 1.96 * se) * scale,
        "hi95": (mean + 1.96 * se) * scale,
        "lo_thr": (mean - threshold() * se) * scale,
    }


def breakeven(weekly: pd.DataFrame) -> dict:
    """Стоимость единицы объёма для исхода 3 (определена до поиска, по аудиту).

    Объём — оборот книги в капиталах за неделю. paid — фактически уплаченная
    стоимость единицы объёма: (комиссия + спред + проскальзывание) / оборот.
    c0 — безубыточная: при ней среднее D = 0, то есть
    c0 = среднее(D^gross − делистинг) / средний оборот; спред делистинга
    остаётся как есть. c_thr — наибольшая стоимость, при которой
    t_rule(D^gross − делистинг − c·оборот) ещё выше порога; NaN, если порог
    не проходит и при нулевой стоимости.
    """
    turnover = weekly["turnover"]
    base = weekly["D_gross"] - weekly["delisting"]
    mean_turn = float(turnover.mean())
    paid = float(weekly[["fee", "spread", "slippage"]].sum(axis=1).mean()) / mean_turn
    c0 = float(base.mean()) / mean_turn
    thr = threshold()

    def t_at(c: float) -> float:
        return t_rule(base - c * turnover)

    c_thr = float("nan")
    if c0 > 0 and t_at(0.0) > thr:
        lo, hi = 0.0, c0
        for _ in range(80):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if t_at(mid) > thr else (lo, mid)
        c_thr = lo
    return {"paid": paid, "c0": c0, "c_thr": c_thr, "turnover_year": mean_turn * 52}


def ensemble(preds: pd.DataFrame, weights: dict) -> pd.Series:
    """p = Σ_k вес_k · p_k по весам замороженного JSON (по 0.2); NaN — поломка."""
    if set(weights) != set(MODELS) or any(
        abs(weights[n] - 1 / len(MODELS)) > 1e-12 for n in MODELS
    ):
        raise Breakage(f"веса ансамбля в JSON не равны зарегистрированным 0.2: {weights}")
    cols = [f"p_{n}" for n in MODELS]
    if not np.isfinite(preds[cols].to_numpy(dtype=float)).all():
        raise Breakage("прогноз модели NaN в ансамбле")
    return sum(weights[n] * preds[f"p_{n}"] for n in MODELS)


def forward_e(x: np.ndarray, tau: float = 1 / np.sqrt(52)) -> np.ndarray:
    """e-процесс односторонней полунормальной смеси по нормированному ряду x."""
    from scipy.stats import norm

    s = np.cumsum(x)
    n = np.arange(1, len(x) + 1)
    v = 1 + n * tau**2
    return 2 * v**-0.5 * np.exp(tau**2 * s**2 / (2 * v)) * norm.cdf(tau * s / np.sqrt(v))
