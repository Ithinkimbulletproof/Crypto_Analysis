"""
Попытка 37: `research/scripts/ml37.py`, `ml_timing37.py`, `ml_hpo37.py`.

Спецификация — research/README.md, раздел «Попытка 37: ML-ансамбль для
тайминга ликвидных перпов — предрегистрация». Тесты написаны ДО поиска
гиперпараметров и до первого прогона на данных и закрепляют каналы утечки:

* счётчик 37 и порог 2.1585; календари 243 / 197 / 46 недель, 19 перефитов,
  77 оценок HMM;
* жизни контрактов: пауза дольше 7 дней — новая жизнь; конец данных — не
  смерть;
* фондирование: отметка 23:59:59.999 и ровно полночь уходят в сутки t+1;
  фантомные начисления в неживые дни отбрасываются; разные дубли — поломка;
* признаки и метки на t не меняются при обрезке данных после t;
* фильтр HMM — прямой проход: равен последней строке predict_proba на
  префиксе, не зависит от наблюдений после t, сглаживание от него отличается;
* purge: строки обучения ≤ S − 15, метки кончаются ≤ S − 8;
* окна LSTM не пересекают начало жизни и кончаются на t;
* учёт книги сходится с закрытой формулой; эталоны ŵ_i и D_fast;
* таблица исходов сверху вниз; отказ шага 1 видеть метки и доходности;
* отказ шага 2 без заморозки; детерминизм моделей.

Сети и реальных данных здесь нет: всё считается на синтетических кадрах.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research.scripts import ml37 as m
from research.scripts import ml_timing37 as mt

UTC = "UTC"


def day(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz=UTC)


# ════════════════════════════════════════════════════════════════
# Синтетика
# ════════════════════════════════════════════════════════════════


def synthetic_klines(symbols, start="2019-12-31", end="2020-09-30", seed=0, holes=None):
    """Дневные бары перпов: случайное блуждание, taker около половины оборота."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(day(start), day(end), freq="D")
    frames = []
    for k, sym in enumerate(symbols):
        ret = rng.normal(0, 0.03 + 0.005 * k, len(dates))
        close = 100 * np.exp(np.cumsum(ret))
        high = close * np.exp(np.abs(rng.normal(0, 0.01, len(dates))))
        low = close * np.exp(-np.abs(rng.normal(0, 0.01, len(dates))))
        qv = np.exp(rng.normal(17 - k, 0.3, len(dates)))
        frame = pd.DataFrame(
            {
                "symbol": sym,
                "date": dates,
                "open": close,
                "high": high,
                "low": low,
                "close": close,
                "volume": qv / close,
                "quote_volume": qv,
                "trades": 1000,
                "taker_buy_quote_volume": qv * rng.uniform(0.4, 0.6, len(dates)),
            }
        )
        if holes and sym in holes:
            frame = frame[~frame["date"].isin(holes[sym])]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def synthetic_inputs(symbols=("BTCUSDT", "ETHUSDT", "XRPUSDT"), end="2020-09-30"):
    klines = synthetic_klines(symbols, end=end)
    premium = klines[["symbol", "date"]].copy()
    premium["close"] = np.random.default_rng(1).normal(0, 1e-4, len(premium))
    stamps = [
        {
            "symbol": sym,
            "calc_time": int((d + pd.Timedelta(hours=hour)).timestamp() * 1000),
            "funding_interval_hours": 8,
            "last_funding_rate": 1e-4,
        }
        for sym in symbols
        for d in pd.date_range(day("2019-12-31"), day(end), freq="D")
        for hour in (0, 8, 16)
    ]
    funding = pd.DataFrame(stamps)
    spot = klines[
        ["symbol", "date", "high", "low", "close", "volume", "quote_volume", "trades"]
    ].copy()
    return {"klines": klines, "premium": premium, "funding": funding, "spot": spot}


def cut_inputs(inputs, cut):
    from research.scripts.binance_archive import _normalize_epoch

    out = {k: v[v["date"] <= cut] for k, v in inputs.items() if k != "funding"}
    stamp = _normalize_epoch(inputs["funding"]["calc_time"]).round("h").floor("D")
    out["funding"] = inputs["funding"][np.asarray(stamp <= cut)]
    return out


# ════════════════════════════════════════════════════════════════
# Счётчик и календари
# ════════════════════════════════════════════════════════════════


def test_counter_and_threshold():
    assert m.TRIALS == 37
    assert m.threshold() == pytest.approx(2.1585, abs=1e-4)


def test_calendars_match_registration():
    m.check_calendars()
    cuts = m.samples()
    assert (
        len(cuts["P"]) == 243
        and cuts["P"][0] == day("2022-01-03")
        and cuts["P"][-1] == day("2026-08-24")
    )
    assert len(cuts["P_post"]) == 197 and len(cuts["B"]) == 46
    assert [len(cuts[str(y)]) for y in range(2022, 2027)] == [52, 52, 53, 52, 34]
    assert len(m.refit_dates()) == 19 and m.refit_dates()[-1] == day("2026-07-01")
    assert len(m.hmm_months()) == 77
    assert (m.DISC_LAST_ROW - m.DISC_FIRST).days + 1 == m.DISC_DAYS


def test_folds_purge_dates():
    assert m.train_end(day("2021-01-01")) == day("2020-12-17")
    assert m.train_end(day("2021-04-01")) == day("2021-03-17")
    assert m.train_end(day("2021-10-01")) == day("2021-09-16")


def test_refit_for():
    assert m.refit_for(day("2022-03-28")) == day("2022-01-01")
    assert m.refit_for(day("2022-04-04")) == day("2022-04-01")
    with pytest.raises(m.Breakage):
        m.refit_for(day("2021-12-27"))


# ════════════════════════════════════════════════════════════════
# Жизни, фондирование
# ════════════════════════════════════════════════════════════════


def test_lives_pause_and_data_end():
    holes = {"ETHUSDT": pd.date_range(day("2020-03-01"), day("2020-03-09"), freq="D")}
    k = synthetic_klines(["ETHUSDT"], end="2020-04-30", holes=holes)
    k.loc[k["date"] == day("2020-02-01"), "trades"] = 0  # неживой бар
    bars = m.live_bars(k, day("2020-04-30"))
    assert day("2020-02-01") not in set(bars["date"])
    assert bars["life"].nunique() == 2  # пауза 10 дней
    first = bars[bars["life"] == bars["life"].min()]
    assert first["life_end"].iloc[-1]  # смерть известна: дальше 7 дней ничего
    assert not bars["life_end"].iloc[-1]  # последний бар данных — не смерть


def test_funding_midnight_goes_to_next_day_and_phantoms_drop():
    k = synthetic_klines(["BTCUSDT"], start="2020-01-01", end="2020-01-05")
    k.loc[k["date"] == day("2020-01-05"), "trades"] = 0
    bars = m.live_bars(k, day("2020-01-05"))
    late = int((day("2020-01-02") - pd.Timedelta(milliseconds=1)).timestamp() * 1000)
    exact = int(day("2020-01-03").timestamp() * 1000)
    phantom = int(day("2020-01-05").timestamp() * 1000) + 8 * 3600 * 1000
    f = pd.DataFrame(
        {"symbol": "BTCUSDT", "calc_time": [late, exact, phantom], "funding_interval_hours": 8,
         "last_funding_rate": [1e-4, 2e-4, 3e-4]}
    )  # fmt: skip
    daily, report = m.funding_daily(f, bars)
    got = dict(zip(daily["date"], daily["f"], strict=True))
    assert got == {day("2020-01-02"): 1e-4, day("2020-01-03"): 2e-4}
    assert report.phantom == 1


def test_funding_far_from_hour_and_conflicting_duplicates_break():
    k = synthetic_klines(["BTCUSDT"], start="2020-01-01", end="2020-01-05")
    bars = m.live_bars(k, day("2020-01-05"))
    far = int((day("2020-01-02") + pd.Timedelta(minutes=20)).timestamp() * 1000)
    with pytest.raises(m.Breakage):
        m.funding_daily(pd.DataFrame({"symbol": "BTCUSDT", "calc_time": [far], "funding_interval_hours": 8,
                                      "last_funding_rate": [1e-4]}), bars)  # fmt: skip
    t0 = int(day("2020-01-02").timestamp() * 1000)
    dup = pd.DataFrame({"symbol": "BTCUSDT", "calc_time": [t0, t0], "funding_interval_hours": 8,
                        "last_funding_rate": [1e-4, 2e-4]})  # fmt: skip
    with pytest.raises(m.Breakage):
        m.funding_daily(dup, bars)
    same = dup.assign(last_funding_rate=1e-4)
    daily, report = m.funding_daily(same, bars)
    assert report.duplicates == 1 and daily["f"].iloc[0] == 1e-4


def test_spot_mapping_and_exclusions():
    assert m.spot_symbol("1000PEPEUSDT", day("2024-01-01")) == "PEPEUSDT"
    assert m.spot_symbol("LUNAUSDT", day("2022-05-30")) == "LUNAUSDT"
    assert m.spot_symbol("LUNAUSDT", day("2022-06-01")) is None
    assert m.spot_symbol("LUNA2USDT", day("2022-06-01")) == "LUNAUSDT"
    assert m.is_excluded("BTCDOMUSDT") and m.is_excluded("XAUUSDT") and m.is_excluded("USDCUSDT")
    assert not m.is_excluded("BTCUSDT")


# ════════════════════════════════════════════════════════════════
# HMM
# ════════════════════════════════════════════════════════════════


def regime_series(n=300, seed=3):
    rng = np.random.default_rng(seed)
    state = np.repeat([0, 1, 0, 2], n // 4)
    vol = np.array([0.5, 1.5, 3.0])[state]
    return np.column_stack([rng.normal(0, vol), np.log(vol) + rng.normal(0, 0.1, len(vol))])


def test_filter_equals_prefix_predict_proba_and_ignores_future():
    from hmmlearn.hmm import GaussianHMM

    x = regime_series()
    fit = m.fit_hmm(x[:200], day("2020-04-01"))
    z = (x - fit.mean) / fit.sd
    alpha, loglik = m.forward_filter(z, fit.start, fit.trans, fit.means, fit.variances)
    model = GaussianHMM(n_components=3, covariance_type="diag")
    model.startprob_, model.transmat_, model.means_, model.covars_ = (
        fit.start, fit.trans, fit.means, fit.variances,
    )  # fmt: skip
    for t in (50, 150, 299):
        ref = model.predict_proba(z[: t + 1])[-1]
        assert np.abs(alpha[t] - ref).max() < 1e-8
    assert loglik == pytest.approx(model.score(z), rel=1e-9)
    z2 = z.copy()
    z2[151:] += 5.0  # будущее после t = 150 другое
    alpha2, _ = m.forward_filter(z2, fit.start, fit.trans, fit.means, fit.variances)
    assert np.abs(alpha2[:151] - alpha[:151]).max() == 0.0
    smoothed = model.predict_proba(z)
    assert np.abs(smoothed - alpha).max() > 1e-3  # тест ловит подмену фильтра сглаживанием


def test_hmm_fit_bitwise_repeatable_from_longer_array():
    """EM в один поток BLAS: побитово одинаков при повторе и при срезе из более длинного ряда."""
    x = regime_series(n=600)
    a = m.fit_hmm(x[:300], day("2020-04-01"))
    b = m.fit_hmm(x[:300].copy(), day("2020-04-01"))
    c = m.fit_hmm(np.concatenate([x, x])[:300], day("2020-04-01"))
    for other in (b, c):
        assert np.array_equal(a.trans, other.trans) and np.array_equal(a.means, other.means)
        assert np.array_equal(a.variances, other.variances)


def test_hmm_column_point_in_time():
    k = synthetic_klines(["BTCUSDT"], end="2020-07-31")
    bars = m.live_bars(k, day("2020-07-31"))
    obs = m.hmm_observations(bars)
    months = m.hmm_months()[m.hmm_months() <= day("2020-07-31")]
    col, fits = m.hmm_column(obs, months)
    obs_cut = obs[obs["date"] <= day("2020-05-31")]
    col_cut, _ = m.hmm_column(obs_cut, months[months <= day("2020-05-31")])
    a = col[col["date"] <= day("2020-05-31")].dropna()
    b = col_cut.dropna()
    assert len(a) == len(b) > 0
    assert np.allclose(
        a[["hmm_mid", "hmm_high"]].to_numpy(), b[["hmm_mid", "hmm_high"]].to_numpy(), atol=0
    )
    assert col[col["date"] < day("2020-04-01")][["hmm_mid", "hmm_high"]].isna().all().all()
    assert [f.month for f in fits] == list(months)


# ════════════════════════════════════════════════════════════════
# Признаки, метка, инвариантность к обрезке
# ════════════════════════════════════════════════════════════════


def test_features_invariant_to_truncation():
    inputs = synthetic_inputs()
    end = day("2020-09-30")
    full = m.build_dataset(inputs, end)
    cut = day("2020-08-15")
    part = m.build_dataset(cut_inputs(inputs, cut), cut)
    a = part.features[part.features["date"] <= cut].set_index(["symbol", "date"])[list(m.FEATURES)]
    b = full.features.set_index(["symbol", "date"]).reindex(a.index)[list(m.FEATURES)]
    av, bv = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
    assert (np.isnan(av) == np.isnan(bv)).all()
    assert np.nanmax(np.abs(av - bv)) == 0.0
    assert np.isfinite(av).all(axis=1).sum() > 100  # признаки действительно посчитаны


def test_feature_formulas_on_known_series():
    inputs = synthetic_inputs(symbols=("BTCUSDT",), end="2020-06-30")
    ds = m.build_dataset(inputs, day("2020-06-30"))
    f = ds.features[ds.features["symbol"] == "BTCUSDT"].set_index("date")
    k = inputs["klines"].set_index("date")
    t = day("2020-05-15")
    ell = np.log(k["close"]).diff()
    s60 = ell.loc[:t].iloc[-60:].std(ddof=1)
    assert f.loc[t, "ret_7"] == pytest.approx(
        np.log(k.loc[t, "close"] / k["close"].loc[:t].iloc[-8]) / (s60 * np.sqrt(7))
    )
    assert f.loc[t, "tb_1"] == pytest.approx(
        k.loc[t, "taker_buy_quote_volume"] / k.loc[t, "quote_volume"] - 0.5
    )
    assert f.loc[t, "fund_1"] == pytest.approx(365 * 3e-4)
    assert f.loc[t, "btc_ret_7"] == pytest.approx(f.loc[t, "ret_7"])


def test_labels_gap_death_and_truncation():
    holes = {"ETHUSDT": [day("2020-03-08")]}
    k = synthetic_klines(["ETHUSDT"], end="2020-03-20", holes=holes)
    bars = m.live_bars(k, day("2020-03-31"))  # смерть 2020-03-20 известна
    lab = m.labels(bars, day("2020-03-31"), day("2020-03-31")).set_index("date")
    c = k.set_index("date")["close"]
    assert lab.loc[day("2020-03-01"), "gap"]  # t+7 = 03-08 — пропуск
    assert lab.loc[day("2020-03-01"), "y"] == int(c[day("2020-03-07")] > c[day("2020-03-01")])
    assert lab.loc[day("2020-03-18"), "delisted"]
    assert lab.loc[day("2020-03-18"), "y"] == int(c[day("2020-03-20")] > c[day("2020-03-18")])
    # обрезка данных: метки, известные к обрезке, не меняются
    alive = synthetic_klines(["ETHUSDT"], end="2020-06-30")
    full = m.labels(m.live_bars(alive, day("2020-06-30")), day("2020-05-31"), day("2020-06-30"))
    cut_bars = m.live_bars(alive[alive["date"] <= day("2020-05-31")], day("2020-05-31"))
    part = m.labels(cut_bars, day("2020-05-31"), day("2020-05-31"))
    merged = part.merge(full, on=["symbol", "date"], suffixes=("_p", "_f"))
    assert len(merged) == len(part) and (merged["y_p"] == merged["y_f"]).all()
    assert part["exit_date"].max() <= day("2020-05-31")


def test_training_rows_purge():
    dates = pd.date_range(day("2020-07-04"), day("2021-03-31"), freq="D")
    rows = pd.DataFrame(
        {"symbol": "X", "date": dates, "exit_date": dates + pd.Timedelta(days=7), "y": 1}
    )
    s = day("2021-01-01")
    train = m.training_rows(rows, m.DISC_FIRST, s)
    assert train["date"].max() == day("2020-12-17")
    assert train["exit_date"].max() <= s - pd.Timedelta(days=8)


# ════════════════════════════════════════════════════════════════
# Окна LSTM и модели
# ════════════════════════════════════════════════════════════════


def toy_features(n=120, symbols=("A", "B")):
    rng = np.random.default_rng(0)
    frames = []
    for sym in symbols:
        frame = pd.DataFrame(rng.normal(size=(n, len(m.FEATURES))), columns=list(m.FEATURES))
        frame.insert(0, "symbol", sym)
        frame.insert(1, "date", pd.date_range(day("2020-01-01"), periods=n, freq="D"))
        frame.insert(2, "life", 0)
        frame.insert(3, "bar", np.arange(n))
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def test_windows_end_at_t_and_stay_in_life():
    feats = toy_features()
    win = m.Windows(feats)
    scaler = m.Scaler(np.zeros(len(m.FEATURES)), np.ones(len(m.FEATURES)))
    rows = feats[(feats["symbol"] == "B") & (feats["bar"] == 100)]
    x = win.build(rows, 24, scaler)
    assert x.shape == (1, 24, len(m.FEATURES))
    expected = np.clip(
        feats[(feats["symbol"] == "B")].iloc[77:101][list(m.FEATURES)].to_numpy(), -5, 5
    )
    assert np.array_equal(x[0], expected)
    early = feats[(feats["symbol"] == "B") & (feats["bar"] == 10)]
    with pytest.raises(m.Breakage):
        win.build(early, 24, scaler)


def toy_train(n=400, seed=0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.normal(size=(n, len(m.FEATURES))), columns=list(m.FEATURES))
    frame["y"] = (frame["ret_1"] + rng.normal(0, 1, n) > 0).astype(int)
    return frame


@pytest.mark.parametrize("name", ["xgb", "lgb", "catboost", "logreg"])
def test_tree_models_deterministic_and_bounded(name):
    import optuna

    params = m.suggest(optuna.trial.FixedTrial(_fixed(name)), name)
    train, test = toy_train(), toy_train(100, 1)
    (p1,), _, _ = m.fit_predict(name, params, train, [test])
    (p2,), _, _ = m.fit_predict(name, params, train, [test])
    assert np.array_equal(p1, p2)
    assert ((p1 >= 0) & (p1 <= 1)).all()


def _fixed(name):
    return {
        "xgb": {"n_estimators": 300, "max_depth": 3, "learning_rate": 0.05, "subsample": 0.8,
                "colsample_bytree": 0.6, "reg_alpha": 1, "reg_lambda": 1, "min_child_weight": 2, "gamma": 0},
        "lgb": {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 20, "max_depth": 3, "subsample": 0.8,
                "colsample_bytree": 0.6, "reg_alpha": 1, "reg_lambda": 1, "min_child_samples": 20,
                "min_child_weight": 0.01},
        "catboost": {"iterations": 300, "depth": 4, "learning_rate": 0.05, "l2_leaf_reg": 3, "border_count": 64,
                     "bagging_temperature": 1, "random_strength": 1},
        "logreg": {"C": 1.0, "penalty": "l1"},
    }[name]  # fmt: skip


def test_suggest_types_follow_django_rule():
    import optuna

    for name in m.MODELS:
        trial = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0)).ask()
        params = m.suggest(trial, name)
        for key, spec in m.SPACES[name].items():
            if isinstance(spec, list):
                assert params[key] in spec
            elif all(isinstance(v, int) for v in spec):
                assert isinstance(params[key], int) and spec[0] <= params[key] <= spec[1]
            else:
                assert isinstance(params[key], float)
    assert m.SPACES["catboost"]["bagging_temperature"] == (0, 5)


def test_catboost_bayesian_makes_bagging_temperature_live():
    model = m.make_tree("catboost", _fixed("catboost"))
    assert model.get_params()["bootstrap_type"] == "Bayesian"


def test_lstm_deterministic_on_tiny_data():
    feats = toy_features(n=80, symbols=("A",))
    rng = np.random.default_rng(1)
    rows = feats[feats["bar"] >= 30].copy()
    rows["y"] = rng.integers(0, 2, len(rows))
    params = {
        "hidden_size": 64,
        "num_layers": 1,
        "dropout": 0.1,
        "lr": 1e-3,
        "attention_heads": 1,
        "seq_len": 24,
    }
    win = m.Windows(feats)
    (p1,), _, _ = m.fit_predict("lstm", params, rows, [rows], win)
    (p2,), _, _ = m.fit_predict("lstm", params, rows, [rows], win)
    assert np.abs(p1 - p2).max() < 1e-6


# ════════════════════════════════════════════════════════════════
# Книга, эталоны, вердикт
# ════════════════════════════════════════════════════════════════


def book_rows(weeks, w_values, r=0.0, symbol="A", delisted=None):
    rows = []
    for k, (t, w) in enumerate(zip(weeks, w_values, strict=True)):
        rows.append({"symbol": symbol, "date": t, "v": 0.1, "w": w, "R": r, "r": r,
                     "delisted": delisted is not None and k == delisted, "base_w": 0.0, "base_fast": 0.0})  # fmt: skip
    return pd.DataFrame(rows)


def test_book_costs_match_closed_formula():
    weeks = m.mondays(day("2022-01-03"), day("2022-01-17"))
    book = book_rows(weeks, [0.5, -0.5, 0.25])
    params = {(t, "A"): (0.001, 0.0, 1e12) for t in weeks}  # проскальзывание ≈ 0
    out = m.run_book(book, params, weeks)
    cap = m.CAPITAL
    targets = np.array([0.5, -0.5, 0.25]) * 0.1 * cap
    volumes = [
        abs(targets[0]),
        abs(targets[1] - targets[0]),
        abs(targets[2] - targets[1]) + abs(targets[2]),
    ]
    unit = m.FEE_PERP + 0.001 / 2
    expected = np.array(volumes) * unit / cap
    assert np.allclose(-out["D"].to_numpy(), expected, rtol=1e-6)
    assert (out["D_gross"] == 0).all()


def test_book_drift_and_gross():
    weeks = m.mondays(day("2022-01-03"), day("2022-01-10"))
    book = book_rows(weeks, [1.0, 1.0], r=0.1)
    params = {(t, "A"): (0.0, 0.0, 1e12) for t in weeks}
    out = m.run_book(book, params, weeks)
    # Вторая неделя: дрейф 1.1·цель, объём |цель − 1.1·цель| = 0.1·цель.
    target = 0.1 * m.CAPITAL
    assert out["D_gross"].iloc[0] == pytest.approx(0.1 * 1.0 * 0.1)
    assert -out["D"].iloc[1] + out["D_gross"].iloc[1] == pytest.approx(
        (0.1 * target + 1.1 * target) * m.FEE_PERP / m.CAPITAL
    )


def test_book_delisting_closes_in_its_week():
    weeks = m.mondays(day("2022-01-03"), day("2022-01-10"))
    book = book_rows(weeks[:1], [1.0], r=0.0, delisted=0)
    params = {(t, "A"): (0.002, 0.0, 1e12) for t in weeks}
    out = m.run_book(book, params, weeks)
    target = 0.1 * m.CAPITAL
    assert out["delisting"].iloc[0] == pytest.approx(3 * 0.002 * target / m.CAPITAL)
    assert out["fee"].iloc[1] == 0.0  # закрыто в своей неделе, второй раз не платит


def test_static_benchmark_pools_short_coins():
    weeks = m.mondays(day("2022-01-03"), day("2022-12-26"))
    long_coin = book_rows(weeks[:30], [0.4] * 30, symbol="A")
    short_a = book_rows(weeks[:10], [1.0] * 10, symbol="B")
    short_b = book_rows(weeks[10:20], [-1.0] * 10, symbol="C")
    book = pd.concat([long_coin, short_a, short_b]).assign(in_basket=True)
    w_hat = m.static_benchmark(book)
    assert w_hat["A"] == pytest.approx(0.4)
    assert w_hat["B"] == pytest.approx(0.0) and w_hat["C"] == pytest.approx(0.0)


def test_fast_benchmark_uses_only_past_weeks():
    weeks = m.mondays(day("2022-01-03"), day("2022-06-27"))
    w = np.arange(len(weeks), dtype=float)
    panel_w = pd.DataFrame({"symbol": "A", "date": weeks, "w": w})
    fast = m.fast_benchmark(panel_w, pd.Series({"A": -9.0}))
    assert np.isnan(fast[("A", weeks[7])])  # 7 прошлых недель < 8
    assert fast[("A", weeks[8])] == pytest.approx(w[:8].mean())
    assert fast[("A", weeks[20])] == pytest.approx(w[7:20].mean())  # 13 прошлых, без текущей


def test_classify_top_down():
    rng = np.random.default_rng(0)
    idx = m.samples()["P"]
    strong = pd.Series(0.01 + rng.normal(0, 0.01, len(idx)), index=idx)
    zero = pd.Series(rng.normal(0, 0.01, len(idx)), index=idx)
    zero = zero - zero.mean()
    post = idx[idx >= m.P_POST_FIRST]
    assert m.classify(strong, strong, strong.loc[post], strong)["outcome"] == "1"
    assert m.classify(strong, strong, zero.loc[post], strong)["outcome"] == "2а"
    assert m.classify(strong, strong, strong.loc[post], zero)["outcome"] == "2б"
    assert m.classify(zero, strong, zero.loc[post], zero)["outcome"] == "3"
    assert m.classify(zero, zero, zero.loc[post], zero)["outcome"] == "5"


def test_forward_e_process_monotone_in_sum():
    x = np.full(52, 0.5)
    e = m.forward_e(x)
    assert e[-1] > e[0] > 0
    assert m.forward_e(np.zeros(10))[-1] == pytest.approx(1.0 / np.sqrt(1 + 10 / 52), rel=1e-9)


# ════════════════════════════════════════════════════════════════
# Гигиена шагов
# ════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("col", ["y", "R", "r", "w", "D", "exit_close"])
def test_step1_refuses_returns(col):
    frame = pd.DataFrame({"symbol": ["A"], "date": [day("2022-01-03")], col: [0.1]})
    with pytest.raises(m.Breakage):
        mt.refuse_returns(frame)


def test_step2_refuses_without_freeze(monkeypatch, tmp_path):
    monkeypatch.setattr(mt, "FROZEN_HPO_SHA256", "")
    with pytest.raises(m.Breakage):
        mt.check_frozen(None)
    fake = tmp_path / "attempt37_hpo.json"
    fake.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(mt, "FROZEN_HPO_SHA256", "0" * 64)
    monkeypatch.setattr(mt, "HPO_JSON", fake)
    monkeypatch.setattr(mt, "REPO", tmp_path)
    with pytest.raises((m.Breakage, ValueError)):
        mt.check_frozen(None)


def test_canonical_csv_is_stable():
    frame = pd.DataFrame({"date": [day("2021-01-02"), day("2021-01-01")], "symbol": ["B", "A"],
                          "x": [1 / 3, 2 / 3 + 1e-15]})  # fmt: skip
    text = m.canonical_csv(frame, ["date", "symbol", "x"]).decode()
    assert text == "date,symbol,x\n2021-01-01,A,0.6666666667\n2021-01-02,B,0.3333333333\n"


def test_features_and_groups_cover_contract():
    assert len(m.FEATURES) == 26
    assert sorted(sum(m.GROUPS.values(), ())) == sorted(m.FEATURES)
    assert m.BUDGETS == {"logreg": 40, "xgb": 100, "lgb": 100, "catboost": 100, "lstm": 25}
