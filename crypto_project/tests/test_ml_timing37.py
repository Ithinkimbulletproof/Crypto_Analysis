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
    book = pd.concat(
        [book_rows(weeks[:1], [1.0], r=0.0, delisted=0), book_rows(weeks, [0.0, 0.0], symbol="B")]
    )
    params = {(t, s): (0.002, 0.0, 1e12) for t in weeks for s in ("A", "B")}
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
    fast = m.fast_benchmark(panel_w)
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
        mt.check_frozen_files()
    fake = tmp_path / "attempt37_hpo.json"
    fake.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(mt, "FROZEN_HPO_SHA256", "0" * 64)
    monkeypatch.setattr(mt, "HPO_JSON", fake)
    monkeypatch.setattr(mt, "REPO", tmp_path)
    with pytest.raises((m.Breakage, ValueError)):
        mt.check_frozen_files()


def test_canonical_csv_is_stable():
    frame = pd.DataFrame({"date": [day("2021-01-02"), day("2021-01-01")], "symbol": ["B", "A"],
                          "x": [1 / 3, 2 / 3 + 1e-15]})  # fmt: skip
    text = m.canonical_csv(frame, ["date", "symbol", "x"]).decode()
    assert text == "date,symbol,x\n2021-01-01,A,0.6666666667\n2021-01-02,B,0.3333333333\n"


def test_features_and_groups_cover_contract():
    assert len(m.FEATURES) == 26
    assert sorted(sum(m.GROUPS.values(), ())) == sorted(m.FEATURES)
    assert m.BUDGETS == {"logreg": 40, "xgb": 100, "lgb": 100, "catboost": 100, "lstm": 25}


# ════════════════════════════════════════════════════════════════
# Аудит до поиска (2026-10-09): каждый тест падает на коде a1b40fa
# ════════════════════════════════════════════════════════════════


def without_after(inputs, symbol, last):
    """Те же входы, но у symbol нет баров (перп, премия, спот) после last."""
    out = dict(inputs)
    for key in ("klines", "premium", "spot"):
        frame = inputs[key]
        out[key] = frame[~((frame["symbol"] == symbol) & (frame["date"] > last))]
    return out


FOUR = ("BTCUSDT", "ETHUSDT", "XRPUSDT", "LTCUSDT")


def test_median_member_death_does_not_change_features_of_day():
    """M_t строится по барам ≤ t: смерть члена M_t в день t (её видно только по
    барам t+1..t+7) не меняет признаков дня t ни у одной монеты."""
    inputs = synthetic_inputs(symbols=FOUR)
    t = day("2020-08-15")
    end = day("2020-09-30")
    alive = m.build_dataset(inputs, end)
    dead = m.build_dataset(without_after(inputs, "XRPUSDT", t), end)
    assert dead.bars[(dead.bars["symbol"] == "XRPUSDT")]["life_end"].iloc[-1]
    a = alive.features[alive.features["date"] <= t].set_index(["symbol", "date"])[list(m.FEATURES)]
    b = dead.features.set_index(["symbol", "date"]).reindex(a.index)[list(m.FEATURES)]
    av, bv = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
    assert (np.isnan(av) == np.isnan(bv)).all()
    assert np.nanmax(np.abs(av - bv)) == 0.0
    assert np.isfinite(a.loc[("BTCUSDT", t), ["rel_30", "mkt_fund_7"]]).all()


def test_dying_perp_stays_in_panel_until_its_last_bar():
    inputs = synthetic_inputs(symbols=FOUR)
    t = day("2020-08-15")
    ds = m.build_dataset(without_after(inputs, "XRPUSDT", t), day("2020-09-30"))
    xrp = set(ds.panel[ds.panel["symbol"] == "XRPUSDT"]["date"])
    assert t - pd.Timedelta(days=1) in xrp and t not in xrp  # И2': последний бар не допускается
    med = set(ds.median[ds.median["symbol"] == "XRPUSDT"]["date"])
    assert t in med  # а в M_t монета дня t остаётся: признак не знает будущего


def test_invariance_check_sees_dates_right_before_cut(monkeypatch):
    """Проверка шага 1 сверяет признаки на всех датах ≤ обрезки. Смерть за 3 дня
    до обрезки в обрезанных данных ещё не видна: без утечки признаки совпадают,
    а подсаженная утечка (M_t по И2', как до аудита) ловится. Старая проверка
    смотрела только даты ≤ обрезка − 7 и утечку пропускала."""
    inputs = without_after(synthetic_inputs(symbols=FOUR), "XRPUSDT", day("2020-08-12"))
    cut = day("2020-08-15")
    full = m.build_dataset(inputs, day("2020-09-30"))
    assert mt.invariance_check(inputs, full, [cut]) == 0.0
    clean = m.admission

    def leaking(bars, spot_live):
        frame = clean(bars, spot_live)
        frame["admit_median"] &= ~frame["life_end"]
        return frame

    monkeypatch.setattr(m, "admission", leaking)
    leaky = m.build_dataset(inputs, day("2020-09-30"))
    assert mt.invariance_check(inputs, leaky, [cut]) > 0.0


def test_death_exactly_at_t_plus_7_is_delisting():
    k = synthetic_klines(["ETHUSDT"], end="2020-03-20")
    bars = m.live_bars(k, day("2020-03-31"))
    fwd = m.forward_close(bars, day("2020-03-31")).set_index("date")
    row = fwd.loc[day("2020-03-13")]  # t + 7 = 2020-03-20 = последний бар жизни
    assert row["delisted"] and not row["gap"]
    assert row["exit_close"] == k.set_index("date").loc[day("2020-03-20"), "close"]
    assert not fwd.loc[day("2020-03-12"), "delisted"]  # t + 7 = 03-19: жизнь ещё идёт


def test_fast_benchmark_window_is_calendar_quarter():
    weeks = m.mondays(day("2022-01-03"), day("2023-03-27"))
    w = np.full(len(weeks), np.nan)
    w[:10], w[50:60] = 1.0, -1.0
    present = ~np.isnan(w)
    present[55] = True  # в панели, но без прогноза
    w[55] = np.nan
    panel_w = pd.DataFrame({"symbol": "A", "date": weeks[present], "w": w[present]})
    fast = m.fast_benchmark(panel_w)
    assert np.isnan(fast[("A", weeks[50])])  # прошлые недели — год назад, вне окна
    assert np.isnan(fast[("A", weeks[58])])  # 7 недель с прогнозом из 8 в панели
    assert fast[("A", weeks[59])] == pytest.approx(-1.0)  # 8 недель с прогнозом


def spot_cost_rows(rows):
    """Спотовые параметры издержек в формате spot_costs."""
    frame = pd.DataFrame(rows, columns=["spot", "date", "spread"])
    return frame.assign(adv_30=1e12, adv_bars=30, range=0.01, rvol_30=0.0)


def test_exit_from_basket_pays_spot_params_of_exit_date():
    weeks = m.mondays(day("2022-01-03"), day("2022-01-17"))
    basket = pd.concat(
        [
            book_rows(weeks[:1], [1.0], symbol="AAAUSDT"),
            book_rows(weeks, [0.5] * 3, symbol="BBBUSDT"),
        ]
    )
    spot = spot_cost_rows(
        [("AAAUSDT", weeks[0], 0.001), ("AAAUSDT", weeks[1], 0.005)]
        + [("BBBUSDT", t, 0.001) for t in weeks]
    )
    params = m.book_cost_params(basket, spot)
    assert params[(weeks[1], "AAAUSDT")][0] == 0.005
    out = m.run_book(basket, params, weeks)
    exit_value = 0.1 * m.CAPITAL  # R = 0: дрейф равен цели
    assert out["spread"].iloc[1] == pytest.approx(exit_value * 0.005 / 2 / m.CAPITAL)


@pytest.mark.parametrize("case", ["eleven", "duplicate", "empty", "loss"])
def test_book_breakages_from_registration(case):
    weeks = m.mondays(day("2022-01-03"), day("2022-01-10"))
    symbols = [f"S{k}" for k in range(11 if case == "eleven" else 10)]
    r = -0.6 if case == "loss" else 0.0
    book = pd.concat([book_rows(weeks, [1.0, 1.0], r=r, symbol=s) for s in symbols])
    if case == "duplicate":
        book = pd.concat([book, book.iloc[:1]])
    if case == "empty":
        book = book[book["date"] == weeks[0]]
    params = {(t, s): (0.0, 0.0, 1e12) for t in weeks for s in symbols}
    with pytest.raises(m.Breakage):
        m.run_book(book, params, weeks)


def test_hmm_observation_must_be_finite():
    k = synthetic_klines(["BTCUSDT"], end="2020-05-31")
    flat = (k["date"] >= day("2020-03-01")) & (k["date"] <= day("2020-03-20"))
    k.loc[flat, "close"] = 100.0  # σ_14 = 0, ln σ = −inf
    with pytest.raises(m.Breakage):
        m.hmm_observations(m.live_bars(k, day("2020-05-31")))


def test_funding_bad_rate_is_missing_not_zero():
    k = synthetic_klines(["BTCUSDT"], start="2020-01-01", end="2020-01-05")
    bars = m.live_bars(k, day("2020-01-05"))
    t2 = int(day("2020-01-02").timestamp() * 1000)
    t3 = int(day("2020-01-03").timestamp() * 1000)
    f = pd.DataFrame(
        {"symbol": "BTCUSDT", "calc_time": [t2, t2 + 8 * 3600_000, t3], "funding_interval_hours": 8,
         "last_funding_rate": ["", "abc", "0.0001"]}
    )  # fmt: skip
    daily, report = m.funding_daily(f, bars)
    got = dict(zip(daily["date"], daily["f"], strict=True))
    assert np.isnan(got[day("2020-01-02")]) and got[day("2020-01-03")] == pytest.approx(1e-4)
    assert report.bad_rate == 2


def django_param_grids() -> dict:
    import ast
    from pathlib import Path

    path = Path(mt.REPO) / "crypto_project/crypto_analysis/ml_models/hyperparams_tuner.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "param_grids" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError("param_grids не найден")


def test_spaces_equal_django_param_grids_and_log_rule():
    import optuna
    from optuna.distributions import (
        CategoricalDistribution,
        FloatDistribution,
        IntDistribution,
    )

    assert django_param_grids() == m.SPACES
    for name in m.MODELS:
        trial = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0)).ask()
        m.suggest(trial, name)
        for key, spec in m.SPACES[name].items():
            dist = trial.distributions[key]
            if isinstance(spec, list):
                assert isinstance(dist, CategoricalDistribution) and list(dist.choices) == spec
            elif all(isinstance(v, int) for v in spec):
                assert isinstance(dist, IntDistribution) and (dist.low, dist.high) == spec
                assert not dist.log
            else:
                assert isinstance(dist, FloatDistribution) and (dist.low, dist.high) == spec
                assert dist.log == (key in {"C", "lr"})  # регистрация: C и lr — лог-шкала


def reference_book(book, params, calendar):
    """Правило сделки регистрации, записанное заново по тексту раздела."""
    cap = m.CAPITAL
    held, out = {}, []
    for i, t in enumerate(calendar):
        rows = book[book["date"] == t].set_index("symbol")
        goal = {s: cap * r.v * r.w for s, r in rows.iterrows()}
        cost = {"fee": 0.0, "spread": 0.0, "slippage": 0.0, "delisting": 0.0}

        def pay(par, size, volume, cost=cost):
            spread, rvol, adv = par
            cost["fee"] += 0.00055 * volume
            cost["spread"] += spread / 2 * volume
            cost["slippage"] += rvol * np.sqrt(min(size / adv, 0.5)) * volume

        for s in sorted(set(held) | set(goal)):
            drift, last = held.get(s, (0.0, None))
            target = goal.get(s, 0.0)
            if target != drift:
                pay(params.get((t, s), last), max(abs(target), abs(drift)), abs(target - drift))
        new, gross, fast = {}, 0.0, 0.0
        for s, r in rows.iterrows():
            par = params[(t, s)]
            gross += r.v * (r.w - r.base_w) * r.r
            fast += r.v * (r.w - r.base_fast) * r.r
            value = goal[s] * (1 + r.R)  # дрейф — по цене R, фондирование — денежный поток
            if r.delisted and goal[s] != 0:
                pay(par, abs(goal[s]), abs(value))
                cost["delisting"] += 3 * par[0] * abs(goal[s])
                value = 0.0
            if value != 0:
                new[s] = (value, par)
        if i == len(calendar) - 1:
            for s, (value, par) in new.items():
                pay(params.get((t + pd.Timedelta(days=7), s), par), abs(value), abs(value))
            new = {}
        held = new
        total = sum(cost.values()) / cap
        out.append({"D": gross - total, "D_fast": fast - total, "D_gross": gross,
                    **{k: v / cap for k, v in cost.items()}})  # fmt: skip
    return pd.DataFrame(out, index=calendar)


def test_book_matches_rule_written_from_registration():
    """Случайная книга из 6 монет с входами, выходами, делистингом и сменой знака."""
    rng = np.random.default_rng(7)
    weeks = m.mondays(day("2022-01-03"), day("2022-03-28"))
    symbols = [f"C{k}" for k in range(6)]
    rows = []
    for t in weeks:
        for s in rng.choice(symbols, size=rng.integers(2, 6), replace=False):
            big_r = rng.normal(0, 0.1)
            rows.append({"symbol": s, "date": t, "v": rng.uniform(0.02, 0.1), "w": rng.uniform(-1, 1),
                         "R": big_r, "r": big_r - rng.normal(0, 0.002), "delisted": False,
                         "base_w": rng.uniform(-0.3, 0.3), "base_fast": rng.uniform(-0.3, 0.3)})  # fmt: skip
    book = pd.DataFrame(rows)
    book.loc[book.index[5], "delisted"] = True
    params = {
        (t + pd.Timedelta(days=d), s): (rng.uniform(5e-4, 2e-3), rng.uniform(0.02, 0.08), rng.uniform(1e5, 1e7))
        for t in weeks for s in symbols for d in (0, 7) if rng.random() < 0.9 or d == 0
    }  # fmt: skip
    got = m.run_book(book, params, weeks)
    ref = reference_book(book, params, weeks)
    for col in ref.columns:
        assert np.allclose(got[col].to_numpy(), ref[col].to_numpy(), rtol=0, atol=1e-15), col


def test_code_hash_covers_step2_and_dependencies():
    files = mt.code_files()
    for name in ("ml37.py", "ml_hpo37.py", "ml_timing37.py", "experiment_common.py",
                 "evaluate_net_alpha.py", "trend_timing.py", "funding_neutral_sorts.py",
                 "binance_archive.py", "common.py"):  # fmt: skip
        assert name in files


def write_scripts(folder, frozen_value="", extra=""):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "ml37.py").write_text("from . import helper\n", encoding="utf-8")
    (folder / "helper.py").write_text("X = 1\n", encoding="utf-8")
    (folder / "ml_hpo37.py").write_text("from .ml37 import X\n", encoding="utf-8")
    (folder / "ml_timing37.py").write_text(
        f'A = 1\nFROZEN_HPO_SHA256 = "{frozen_value}"\n{extra}', encoding="utf-8"
    )


def test_code_hash_ignores_only_frozen_constant(tmp_path):
    write_scripts(tmp_path / "a")
    write_scripts(tmp_path / "b", frozen_value="ab" * 32)
    write_scripts(tmp_path / "c", extra="B = 2\n")
    a, b, c = (mt.code_hashes(tmp_path / x) for x in "abc")
    assert set(a) == {"ml37.py", "helper.py", "ml_hpo37.py", "ml_timing37.py"}
    assert a == b  # коммит заморозки хэш не меняет
    assert a["ml_timing37.py"] != c["ml_timing37.py"]  # любая другая правка — меняет


def git_repo(tmp_path):
    import subprocess

    def run(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    run("init", "-q")
    run("config", "user.email", "t@t")
    run("config", "user.name", "t")
    (tmp_path / "research" / "scripts").mkdir(parents=True)
    (tmp_path / "research" / "scripts" / "x.py").write_text("A = 1\n", encoding="utf-8")
    run("add", ".")
    run("commit", "-q", "-m", "init")
    return run


def test_dirty_tree_and_untracked_json_refused(monkeypatch, tmp_path):
    git_repo(tmp_path)
    monkeypatch.setattr(mt, "REPO", tmp_path)
    assert mt.require_clean_tree()  # чистое дерево — HEAD
    json_path = tmp_path / "research" / "attempt37_hpo.json"
    json_path.write_text("{}", encoding="utf-8")
    with pytest.raises(m.Breakage):
        mt.require_committed(json_path)  # не отслеживается (раньше --inspect это пропускал)
    with pytest.raises(m.Breakage):
        mt.require_clean_tree()  # неотслеживаемый файл в research/
    json_path.unlink()
    (tmp_path / "research" / "scripts" / "x.py").write_text("A = 2\n", encoding="utf-8")
    with pytest.raises(m.Breakage):
        mt.require_clean_tree()  # правка кода после заморозки


def tiny_dataset():
    inputs = synthetic_inputs(symbols=FOUR)
    full = m.build_dataset(inputs, day("2020-09-30"))
    rows = m.panel_rows(full, day("2020-05-01"), day("2020-09-30"))
    rows = rows[rows["complete"]]
    lab = m.labels(full.bars, day("2020-09-30"), day("2020-09-30"))
    return full, rows.merge(lab, on=["symbol", "date"], how="inner")


def test_refit_cache_follows_data_and_stdout_has_no_metrics(monkeypatch, tmp_path, capsys):
    full, rows_lab = tiny_dataset()
    calls = []

    def fake_fit(name, params, train, targets, windows=None, log=None, columns=m.FEATURES):
        calls.append(name)
        return [0.5 + 0.01 * np.tanh(t["ret_1"].to_numpy(dtype=float)) for t in targets], None, None

    refits = pd.DatetimeIndex([day("2020-08-01"), day("2020-09-01")])
    monkeypatch.setattr(m, "refit_dates", lambda: refits)
    monkeypatch.setattr(m, "DISC_FIRST", day("2020-05-01"))
    monkeypatch.setattr(m, "fit_predict", fake_fit)
    monkeypatch.setattr(mt, "REFIT_DIR", tmp_path)
    monkeypatch.setattr(mt, "FROZEN_HPO_SHA256", "ab" * 32)
    frozen = {"models": {n: {"best_params": {}} for n in m.MODELS},
              "ensemble": {"weights": dict.fromkeys(m.MODELS, 0.2)}}  # fmt: skip
    code = mt.code_hashes()
    first = mt.refit_predictions(full, rows_lab, frozen, mt.inputs_digest(full, rows_lab), code)
    printed = [line for line in capsys.readouterr().out.splitlines() if line]
    pattern = (
        r"^  перефит \d+/\d+ Q=\d{4}-\d{2}-\d{2}: строк обучения [\d,]+, прогнозов [\d,]+, \d+ с$"
    )
    assert printed and all(__import__("re").match(pattern, line) for line in printed)
    assert len(calls) == 3 * len(m.MODELS)  # два перефита и повтор первого
    calls.clear()
    again = mt.refit_predictions(full, rows_lab, frozen, mt.inputs_digest(full, rows_lab), code)
    assert not calls and np.array_equal(again["p"].to_numpy(), first["p"].to_numpy())
    changed = full.features.copy()
    later = changed["date"] >= day("2020-08-01")
    changed.loc[later, "ret_1"] = changed.loc[later, "ret_1"] * 2  # другие данные периода проверки
    full.features = changed
    redo = mt.refit_predictions(full, rows_lab, frozen, mt.inputs_digest(full, rows_lab), code)
    assert calls  # старый кэш не взят
    assert not np.array_equal(redo["p"].to_numpy(), first["p"].to_numpy())


def test_refit_cache_must_match_targets(tmp_path):
    target = pd.DataFrame({"symbol": ["A", "B"], "date": [day("2022-01-03")] * 2})
    stale = target.iloc[:1].assign(
        pi=0.5, refit=day("2022-01-01"), **{f"p_{n}": 0.5 for n in m.MODELS}
    )
    path = tmp_path / "c.parquet"
    stale.to_parquet(path, index=False)
    with pytest.raises(m.Breakage):
        mt.read_refit_cache(path, target)


def test_ensemble_uses_frozen_weights_and_refuses_nan():
    preds = pd.DataFrame({f"p_{n}": [0.4 + 0.05 * k] for k, n in enumerate(m.MODELS)})
    assert m.ensemble(preds, dict.fromkeys(m.MODELS, 0.2)).iloc[0] == pytest.approx(0.5)
    with pytest.raises(m.Breakage):
        m.ensemble(preds, {**dict.fromkeys(m.MODELS, 0.2), "lstm": 0.3})
    with pytest.raises(m.Breakage):
        m.ensemble(preds.assign(p_lstm=np.nan), dict.fromkeys(m.MODELS, 0.2))


def test_diagnostics_failure_keeps_verdict(monkeypatch, capsys):
    def broken(*args):
        raise KeyError("kappa_by_model")

    monkeypatch.setattr(mt, "diagnostics", broken)
    mt.run_diagnostics(None)
    assert "ДИАГНОСТИКА УПАЛА" in capsys.readouterr().out


def test_breakeven_cost_definition():
    rng = np.random.default_rng(3)
    idx = m.samples()["P"]
    turnover = pd.Series(0.2, index=idx)
    gross = pd.Series(0.004 + rng.normal(0, 0.01, len(idx)), index=idx)
    weekly = pd.DataFrame({"D_gross": gross, "turnover": turnover, "fee": 0.2 * 0.00055,
                           "spread": 0.2 * 0.0001, "slippage": 0.2 * 0.0002, "delisting": 0.0})  # fmt: skip
    be = m.breakeven(weekly)
    assert be["paid"] == pytest.approx(0.00085)
    assert be["c0"] == pytest.approx(gross.mean() / 0.2)
    assert m.t_rule(gross - be["c_thr"] * turnover) == pytest.approx(m.threshold(), abs=1e-6)


def test_verdict_prints_outcome_specific_lines(capsys):
    idx = m.samples()["P"]
    rng = np.random.default_rng(0)
    weekly = pd.DataFrame({"D": rng.normal(0, 0.01, len(idx)), "D_gross": 0.003 + rng.normal(0, 0.01, len(idx)),
                           "D_fast": 0.0, "turnover": 0.2, "fee": 1e-4, "spread": 1e-5, "slippage": 1e-5,
                           "delisting": 0.0}, index=idx)  # fmt: skip
    counters = {
        "no_pred": 0,
        "gap": 0,
        "delisted": 0,
        "missing_funding": 0,
        "held_days": 1,
        "missing_premium": 0,
    }
    res = {
        "t": 0.5,
        "t_gross": 3.0,
        "t_post": 0.1,
        "t_fast": 0.2,
        "C1": False,
        "C2": False,
        "C3": False,
        "outcome": "3",
    }
    mt.print_verdict(res, weekly, m.samples(), counters)
    out = capsys.readouterr().out
    assert "безубыточная стоимость единицы объёма" in out and "оборот" in out


def test_utf8_stdout_survives_cp1251_redirect(monkeypatch):
    import io
    import sys

    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp1251")
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setattr(sys, "stderr", io.TextIOWrapper(io.BytesIO(), encoding="cp1251"))
    mt.utf8_stdout()
    print("Δ ŵ_i π κ σ̂")
    stream.flush()
    assert "ŵ".encode() in raw.getvalue()


def test_fetch_fills_truncated_edges_of_first_and_last_month(monkeypatch):
    from research.scripts import binance_archive as ba

    listed = pd.date_range(day("2020-01-05"), day("2020-02-29"), freq="D")
    monthly = {
        "2020-01": listed[listed.month == 1],
        "2020-02": listed[(listed.month == 2) & (listed.day <= 25)],
    }
    asked = []

    def fetch_file(symbol, period, market, dataset, interval, session):
        asked.append(period)
        if period in monthly:
            return monthly[period]
        stamp = day(period)
        return pd.DatetimeIndex([stamp]) if stamp in listed else None

    def read_csv(raw, columns):
        ms = (raw.tz_convert(None) - pd.Timestamp("1970-01-01")) // pd.Timedelta(milliseconds=1)
        frame = pd.DataFrame(dict.fromkeys(columns, 1.0), index=range(len(raw)))
        frame["open_time"] = ms.to_numpy()
        return frame

    monkeypatch.setattr(ba, "list_months", lambda *a, **k: ["2020-01", "2020-02"])
    monkeypatch.setattr(ba, "fetch_archive_file", fetch_file)
    monkeypatch.setattr(ba, "read_archive_csv", read_csv)
    bars, _, filled = mt.fetch_series("XYZUSDT", "klines")
    assert set(bars["date"]) == set(listed)
    assert filled == 4  # 02-26 .. 02-29 из дневного архива
    assert "2020-01-01" in asked  # начало первого месяца тоже запрошено


def test_discovery_hash_covers_lstm_window_days_outside_panel():
    dates = pd.date_range(day("2021-01-01"), periods=3, freq="D")
    feats = pd.DataFrame({"symbol": "A", "date": dates, "life": 0, "bar": [200, 201, 202]})
    for f in m.FEATURES:
        feats[f] = 0.1
    panel = pd.DataFrame({"symbol": ["A"], "date": [dates[2]], "rank": [1]})
    rows = pd.DataFrame({"symbol": ["A"], "date": [dates[2]], "y": [1], "role": ["t1"]})
    obs = pd.DataFrame({"date": dates, "ell": 0.0, "lsig": 0.0})
    before = m.discovery_hash(feats, panel, rows, obs)
    feats.loc[0, "ret_1"] = 0.2  # день окна LSTM, когда монеты в панели не было
    assert m.discovery_hash(feats, panel, rows, obs) != before


def test_holding_returns_count_days_without_premium():
    k = synthetic_klines(["ETHUSDT"], start="2020-01-01", end="2020-01-20")
    bars = m.live_bars(k, day("2020-01-20"))
    f = pd.DataFrame({"symbol": "ETHUSDT", "date": bars["date"], "f": 1e-4})
    premium = bars[["symbol", "date"]].assign(close=0.0)
    premium = premium[premium["date"] != day("2020-01-05")]
    rows = pd.DataFrame({"symbol": ["ETHUSDT"], "date": [day("2020-01-03")]})
    out = m.holding_returns(bars, f, rows, day("2020-01-20"), premium)
    assert out["missing_premium"].iloc[0] == 1 and out["missing_funding"].iloc[0] == 0


def test_admitted_and_complete_checks():
    count = pd.Series([12, 9], index=[day("2022-01-03"), day("2022-01-10")])
    with pytest.raises(m.Breakage):
        m.check_admitted(count, count.index, "P")
    with pytest.raises(m.Breakage):
        m.check_admitted(count, pd.DatetimeIndex([day("2022-01-17")]), "P")
    rows = pd.DataFrame({"complete": [True] * 98 + [False] * 2})
    with pytest.raises(m.Breakage):
        m.check_complete(rows, "P")


def test_search_loader_refuses_data_after_discovery():
    inputs = synthetic_inputs()
    late = inputs["klines"].iloc[:1].assign(date=day("2022-01-01"))
    inputs["klines"] = pd.concat([inputs["klines"], late])
    with pytest.raises(m.Breakage):
        m.discovery_dataset(inputs)


# ════════════════════════════════════════════════════════════════
# Поиск: хранилище, блокировки, FAIL и поломки
# ════════════════════════════════════════════════════════════════


def test_foreign_study_in_storage_is_refused(tmp_path):
    import optuna

    from research.scripts import ml_hpo37 as hpo

    storage = hpo.storage_url(tmp_path / "s.db")
    optuna.create_study(study_name="a37_logreg_ffffffffffff", storage=storage)
    with pytest.raises(m.Breakage):
        hpo.check_storage(storage, "0" * 64)
    hpo.check_storage(storage, "f" * 64)  # свой хэш — своё исследование


def test_open_study_marks_running_only_for_resumer(tmp_path):
    from optuna.trial import TrialState

    from research.scripts import ml_hpo37 as hpo

    storage = hpo.storage_url(tmp_path / "s.db")
    attrs = {"data_sha256": "0" * 64}
    study = hpo.open_study("xgb", "0" * 64, attrs, storage, resume=True)
    study.ask()  # испытание живого параллельного процесса
    hpo.open_study("xgb", "0" * 64, attrs, storage, resume=False)
    assert study.trials[0].state == TrialState.RUNNING
    hpo.open_study("xgb", "0" * 64, attrs, storage, resume=True)
    assert study.trials[0].state == TrialState.FAIL


def test_model_lock_is_exclusive(monkeypatch, tmp_path):
    from research.scripts import ml_hpo37 as hpo

    monkeypatch.setattr(m, "ATTEMPT_DIR", tmp_path)
    lock = hpo.model_lock("xgb")
    with pytest.raises(m.Breakage):
        hpo.model_lock("xgb")
    lock.release()
    hpo.model_lock("xgb").release()


def toy_folds():
    train, valid = toy_train(200), toy_train(80, 1)
    return [("V1", train, valid), ("V2", train, valid)]


def test_breakage_in_trial_stops_search(monkeypatch):
    import optuna

    from research.scripts import ml_hpo37 as hpo

    def broken(*args, **kwargs):
        raise m.Breakage("прогноз NaN")

    monkeypatch.setattr(m, "fit_predict", broken)
    study = optuna.create_study()
    with pytest.raises(m.Breakage):
        hpo.optimize_model(study, "logreg", hpo.objective_factory("logreg", toy_folds(), None), 10)
    assert len(study.trials) == 1


def test_fail_beyond_ten_percent_stops_search(monkeypatch):
    import optuna

    from research.scripts import ml_hpo37 as hpo

    def failing(*args, **kwargs):
        raise ValueError("ошибка модели")

    monkeypatch.setattr(m, "fit_predict", failing)
    study = optuna.create_study()
    with pytest.raises(m.Breakage):
        hpo.optimize_model(study, "logreg", hpo.objective_factory("logreg", toy_folds(), None), 40)
    assert len(study.trials) == hpo.fail_limit("logreg") + 1 == 5


def test_frozen_counts_rule():
    mt.frozen_counts_ok("lstm", {"COMPLETE": 20, "PRUNED": 3, "FAIL": 2})
    for counts in ({"COMPLETE": 22, "FAIL": 3}, {"COMPLETE": 24}, {"PRUNED": 25}, {"COMPLETE": 26}):
        with pytest.raises(m.Breakage):
            mt.frozen_counts_ok("lstm", counts)


def test_frozen_journal_with_breakage_is_refused():
    ok = {"COMPLETE": 20, "PRUNED": 3, "FAIL": 2}
    mt.frozen_counts_ok("lstm", ok, [{"number": 1, "user_attrs": {"fold_losses": [0.69]}}])
    with pytest.raises(m.Breakage):
        mt.frozen_counts_ok(
            "lstm", ok, [{"number": 3, "user_attrs": {"breakage": "NaN в потерях LSTM"}}]
        )


def test_breakage_survives_rerun_of_full_study(monkeypatch, tmp_path):
    """Поломка в последнем испытании бюджета: повторный запуск видит её, а не FAIL."""
    import optuna

    from research.scripts import ml_hpo37 as hpo

    monkeypatch.setattr(m, "ATTEMPT_DIR", tmp_path)
    monkeypatch.setitem(m.BUDGETS, "logreg", 3)
    storage = hpo.storage_url(tmp_path / "s.db")
    attrs = {"data_sha256": "0" * 64}
    study = hpo.open_study("logreg", "0" * 64, attrs, storage, resume=True)
    study.optimize(lambda trial: 0.69, n_trials=2)
    trial = study.ask()
    trial.set_user_attr("breakage", "прогноз NaN")
    study.tell(trial, state=optuna.trial.TrialState.FAIL)
    for resume in (True, False):
        with pytest.raises(m.Breakage):
            hpo.open_study("logreg", "0" * 64, attrs, storage, resume=resume)


def test_resume_does_not_replay_startup_params(monkeypatch, tmp_path):
    from research.scripts import ml_hpo37 as hpo

    monkeypatch.setattr(m, "ATTEMPT_DIR", tmp_path)
    storage = hpo.storage_url(tmp_path / "s.db")
    attrs = {"data_sha256": "0" * 64}

    def objective(trial):
        m.suggest(trial, "xgb")
        return 0.69

    hpo.open_study("xgb", "0" * 64, attrs, storage, resume=True).optimize(objective, n_trials=4)
    study = hpo.open_study("xgb", "0" * 64, attrs, storage, resume=True)
    study.optimize(objective, n_trials=4)
    first, second = study.trials[:4], study.trials[4:]
    assert all(a.params != b.params for a, b in zip(first, second, strict=True))


def test_parallel_processes_open_fresh_storage(tmp_path):
    """Пять процессов --only на свежем SQLite: все открывают свои исследования."""
    import subprocess
    import sys

    code = (
        "import sys; from pathlib import Path; "
        "from research.scripts import ml37 as m, ml_hpo37 as hpo; "
        "m.ATTEMPT_DIR = Path(sys.argv[1]); "
        "hpo.open_study(sys.argv[2], '0'*64, {'data_sha256': '0'*64}, "
        "hpo.storage_url(Path(sys.argv[1]) / 's.db'), True); print('ok')"
    )
    procs = [
        subprocess.Popen([sys.executable, "-c", code, str(tmp_path), name], cwd=mt.REPO,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        for name in m.MODELS
    ]  # fmt: skip
    results = [proc.communicate(timeout=300) for proc in procs]
    assert [proc.returncode for proc in procs] == [0] * len(procs), [r[1][-400:] for r in results]
