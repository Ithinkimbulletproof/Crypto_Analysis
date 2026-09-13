"""Alpha Decay & Drift monitoring (Фаза 3.7).

Две НЕЗАВИСИМЫЕ диагностики деградации боевой модели ПОСЛЕ Feature Freeze:

* **structural drift** (что стало важным) — SHAP-importance живой модели уехал
  от baseline, снятого с финальных tuned-моделей. Здесь: логика сравнения
  (Kendall-τ ранга + KS-тест распределения важностей + падение суммарной |SHAP|).
* **performance drift** (модель разучилась) — Information Coefficient предсказаний
  к forward-returns падает, распределения фич уезжают (PSI), PELT ловит
  структурный слом на ряде IC.

Модуль — ЧИСТЫЙ compute-слой (numpy / scipy / sklearn / ruptures): метрики +
пороги + вердикт. Источники данных (predictions / returns / feature-снимки),
персист событий и врезка в live — на слое команды/мониторинга (отдельный
инкремент). SHAP-baseline требует финальных tuned-моделей (снимается ПОСЛЕ
июльского bulk-tune), поэтому `shap` и `ruptures` импортятся ЛЕНИВО — модуль
грузится и без них, недоступна лишь соответствующая функция.

Пороги (source-of-truth — compact plan 3.7):
    IC_WARN_BELOW  0.02   IC ниже → сигнал слабеет (warn)
    IC_STOP_BELOW -0.01   IC ниже → модель анти-предсказывает (halt)
    PSI_WARN       0.2    сдвиг распределения фичи (warn)
    PSI_ALARM      0.4    сильный сдвиг (alarm)
    KENDALL_TAU_MIN 0.60  ранг SHAP съехал ниже → structural drift
    KS_PVALUE_MIN   0.01  распределение важностей разошлось → drift
    SHAP_MAGNITUDE_DROP_MAX 0.50  суммарная |SHAP| упала >50% → drift
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import pandas as pd
from scipy import stats

from crypto_analysis.ml_models.seeding import SEED

logger = logging.getLogger(__name__)

IC_WARN_BELOW = 0.02
IC_STOP_BELOW = -0.01
PSI_WARN = 0.2
PSI_ALARM = 0.4
KENDALL_TAU_MIN = 0.60
KS_PVALUE_MIN = 0.01
SHAP_MAGNITUDE_DROP_MAX = 0.50

MIN_SAMPLES_IC = 20
PSI_BINS = 10
PSI_EPSILON = 1e-6


class DriftSeverity(str, Enum):
    OK = "ok"
    WARN = "warn"
    ALARM = "alarm"
    STOP = "stop"


_SEVERITY_ORDER = {
    DriftSeverity.OK: 0,
    DriftSeverity.WARN: 1,
    DriftSeverity.ALARM: 2,
    DriftSeverity.STOP: 3,
}


def _max_severity(a: DriftSeverity, b: DriftSeverity) -> DriftSeverity:
    return a if _SEVERITY_ORDER[a] >= _SEVERITY_ORDER[b] else b


@dataclass
class DriftVerdict:
    severity: DriftSeverity
    ic: float | None = None
    psi_max: float | None = None
    psi_worst_feature: str | None = None
    reasons: list[str] = field(default_factory=list)


def information_coefficient(predictions, forward_returns, method: str = "spearman") -> float:
    """Rank-IC (Spearman по умолчанию) между предсказанным score и forward-return.

    Возвращает nan при <MIN_SAMPLES_IC валидных пар или нулевой дисперсии одной
    из сторон (IC не определён).
    """
    p = np.asarray(predictions, dtype="float64")
    r = np.asarray(forward_returns, dtype="float64")
    if p.shape != r.shape:
        raise ValueError("predictions и forward_returns должны быть одной длины")
    mask = np.isfinite(p) & np.isfinite(r)
    if int(mask.sum()) < MIN_SAMPLES_IC:
        return float("nan")
    pv, rv = p[mask], r[mask]
    if np.std(pv) < 1e-12 or np.std(rv) < 1e-12:
        return float("nan")
    if method == "pearson":
        coef = stats.pearsonr(pv, rv).statistic
    else:
        coef = stats.spearmanr(pv, rv).statistic
    return float(coef)


def rolling_information_coefficient(
    predictions, forward_returns, window: int, method: str = "spearman"
) -> pd.Series:
    """Скользящий IC по окну (для 30д-мониторинга). Возвращает pd.Series длины
    входа: первые window-1 значений — nan."""
    if window <= 0:
        raise ValueError("window должен быть > 0")
    p = np.asarray(predictions, dtype="float64")
    r = np.asarray(forward_returns, dtype="float64")
    if p.shape != r.shape:
        raise ValueError("predictions и forward_returns должны быть одной длины")
    out = np.full(len(p), np.nan)
    for end in range(window, len(p) + 1):
        out[end - 1] = information_coefficient(p[end - window : end], r[end - window : end], method)
    return pd.Series(out)


def population_stability_index(expected, actual, bins: int = PSI_BINS) -> float:
    """PSI между baseline (expected) и текущим (actual) распределением фичи.

    Бины — по квантилям expected; края расширены до ±inf. 0≈идентичны;
    >0.2 сдвиг; >0.4 сильный. nan при нехватке данных / вырожденных краях.
    """
    e = np.asarray(expected, dtype="float64")
    a = np.asarray(actual, dtype="float64")
    e = e[np.isfinite(e)]
    a = a[np.isfinite(a)]
    if len(e) < bins or len(a) < 1:
        return float("nan")
    edges = np.quantile(e, np.linspace(0.0, 1.0, bins + 1))
    edges = np.unique(edges)
    if len(edges) < 3:
        return float("nan")
    edges[0], edges[-1] = -np.inf, np.inf
    e_counts, _ = np.histogram(e, bins=edges)
    a_counts, _ = np.histogram(a, bins=edges)
    e_frac = np.clip(e_counts / e_counts.sum(), PSI_EPSILON, None)
    a_frac = np.clip(a_counts / a_counts.sum(), PSI_EPSILON, None)
    return float(np.sum((a_frac - e_frac) * np.log(a_frac / e_frac)))


def population_stability_report(expected_df, actual_df, features=None) -> dict:
    """PSI по каждой фиче + максимум. Возвращает
    {'per_feature': {feat: psi}, 'max': float, 'worst': str|None}."""
    expected_df = pd.DataFrame(expected_df)
    actual_df = pd.DataFrame(actual_df)
    if features is None:
        features = [c for c in expected_df.columns if c in actual_df.columns]
    per = {
        f: population_stability_index(expected_df[f].to_numpy(), actual_df[f].to_numpy())
        for f in features
    }
    valid = {k: v for k, v in per.items() if np.isfinite(v)}
    if not valid:
        return {"per_feature": per, "max": float("nan"), "worst": None}
    worst = max(valid, key=valid.get)
    return {"per_feature": per, "max": valid[worst], "worst": worst}


def detect_change_points(
    series, penalty: float | None = None, model: str = "l2", min_size: int = 5
) -> list[int]:
    """PELT change-point на 1D-ряде (напр., ряд IC). Возвращает индексы точек
    слома (без финального len(series)). `ruptures` импортится лениво.

    penalty=None → BIC-подобный log(n)·var(x). Плоский ряд (var≈0) → [].
    """
    try:
        import ruptures
    except ImportError as exc:
        raise ImportError(
            "detect_change_points требует пакет 'ruptures' (pip install ruptures)"
        ) from exc
    x = np.asarray(series, dtype="float64")
    x = x[np.isfinite(x)]
    if len(x) < 2 * min_size:
        return []
    var = float(np.var(x))
    if var < 1e-12:
        return []
    if penalty is None:
        penalty = float(np.log(len(x)) * var)
    algo = ruptures.Pelt(model=model, min_size=min_size).fit(x.reshape(-1, 1))
    bkps = algo.predict(pen=penalty)
    return [int(b) for b in bkps if b < len(x)]


def permutation_importance_mda(
    model_factory,
    X,
    y,
    splits,
    n_repeats: int = 5,
    random_state: int = 42,
    scoring: str = "accuracy",
) -> dict:
    """MDA (mean decrease in accuracy) под ГОТОВЫМИ purged CV-splits.

    model_factory() → свежая необученная модель (фит per fold). splits —
    iterable из (train_idx, test_idx); передаётся снаружи (PurgedKFold),
    модуль от конкретного сплиттера не зависит. Возвращает {feature: mean_mda}.
    """
    from sklearn.inspection import permutation_importance

    X = pd.DataFrame(X).reset_index(drop=True)
    y = np.asarray(y)
    features = list(X.columns)
    per_fold: dict = {f: [] for f in features}
    for train_idx, test_idx in splits:
        model = model_factory()
        model.fit(X.iloc[train_idx], y[train_idx])
        result = permutation_importance(
            model,
            X.iloc[test_idx],
            y[test_idx],
            n_repeats=n_repeats,
            random_state=random_state,
            scoring=scoring,
        )
        for i, f in enumerate(features):
            per_fold[f].append(float(result.importances_mean[i]))
    return {f: (float(np.mean(v)) if v else float("nan")) for f, v in per_fold.items()}


def compute_shap_report(model, X, max_samples: int = 500) -> dict:
    """Средняя |SHAP| по фиче для tree-модели. Требует ФИНАЛЬНУЮ tuned-модель
    (baseline снимается ПОСЛЕ bulk-tune) — до этого используется только
    сравнение (shap_drift). `shap` импортится лениво.
    """
    try:
        import shap
    except ImportError as exc:
        raise ImportError("compute_shap_report требует пакет 'shap' (pip install shap)") from exc
    X = pd.DataFrame(X)
    if len(X) > max_samples:
        X = X.sample(max_samples, random_state=SEED)
    explainer = shap.TreeExplainer(model)
    values = np.abs(np.asarray(explainer.shap_values(X)))
    if values.ndim == 3:
        values = values.mean(axis=0)
    mean_abs = np.ravel(values.mean(axis=0))
    return {col: float(v) for col, v in zip(X.columns, mean_abs, strict=True)}


def shap_drift(baseline_importance: dict, current_importance: dict) -> dict:
    """Сравнивает два вектора средней |SHAP| по фичам (dict feature→value).

    Возвращает {kendall_tau, ks_pvalue, magnitude_drop, drifted}. drifted=True
    если ранг съехал (τ<KENDALL_TAU_MIN) ИЛИ распределение важностей разошлось
    (KS p<KS_PVALUE_MIN) ИЛИ суммарная важность упала >SHAP_MAGNITUDE_DROP_MAX.
    """
    common = [
        f
        for f in baseline_importance
        if f in current_importance
        and np.isfinite(baseline_importance[f])
        and np.isfinite(current_importance[f])
    ]
    if len(common) < 3:
        return {
            "kendall_tau": float("nan"),
            "ks_pvalue": float("nan"),
            "magnitude_drop": float("nan"),
            "drifted": None,
        }
    base = np.array([baseline_importance[f] for f in common], dtype="float64")
    cur = np.array([current_importance[f] for f in common], dtype="float64")
    tau = stats.kendalltau(base, cur).statistic
    ks_p = stats.ks_2samp(base, cur).pvalue
    base_sum = float(base.sum())
    magnitude_drop = (base_sum - float(cur.sum())) / base_sum if base_sum > 0 else float("nan")
    drifted = bool(
        (np.isfinite(tau) and tau < KENDALL_TAU_MIN)
        or (np.isfinite(ks_p) and ks_p < KS_PVALUE_MIN)
        or (np.isfinite(magnitude_drop) and magnitude_drop > SHAP_MAGNITUDE_DROP_MAX)
    )
    return {
        "kendall_tau": float(tau),
        "ks_pvalue": float(ks_p),
        "magnitude_drop": float(magnitude_drop),
        "drifted": drifted,
    }


class AlphaDecayMonitor:
    """Performance drift: оценивает IC + PSI и выдаёт DriftVerdict с severity."""

    def __init__(
        self,
        ic_warn: float = IC_WARN_BELOW,
        ic_stop: float = IC_STOP_BELOW,
        psi_warn: float = PSI_WARN,
        psi_alarm: float = PSI_ALARM,
    ):
        self.ic_warn = ic_warn
        self.ic_stop = ic_stop
        self.psi_warn = psi_warn
        self.psi_alarm = psi_alarm

    def evaluate(
        self,
        predictions=None,
        forward_returns=None,
        baseline_features=None,
        recent_features=None,
        ic: float | None = None,
        psi_report: dict | None = None,
    ) -> DriftVerdict:
        """Считает IC (если не передан) и PSI-report (если не передан) и
        сводит их в единый вердикт. Отсутствующая диагностика игнорируется."""
        if ic is None and predictions is not None and forward_returns is not None:
            ic = information_coefficient(predictions, forward_returns)
        if psi_report is None and baseline_features is not None and recent_features is not None:
            psi_report = population_stability_report(baseline_features, recent_features)

        psi_max = psi_report.get("max") if psi_report else None
        worst = psi_report.get("worst") if psi_report else None

        severity = DriftSeverity.OK
        reasons: list[str] = []

        if ic is not None and np.isfinite(ic):
            if ic < self.ic_stop:
                severity = _max_severity(severity, DriftSeverity.STOP)
                reasons.append(f"IC={ic:.4f} < stop {self.ic_stop}")
            elif ic < self.ic_warn:
                severity = _max_severity(severity, DriftSeverity.WARN)
                reasons.append(f"IC={ic:.4f} < warn {self.ic_warn}")

        if psi_max is not None and np.isfinite(psi_max):
            if psi_max > self.psi_alarm:
                severity = _max_severity(severity, DriftSeverity.ALARM)
                reasons.append(f"PSI[{worst}]={psi_max:.3f} > alarm {self.psi_alarm}")
            elif psi_max > self.psi_warn:
                severity = _max_severity(severity, DriftSeverity.WARN)
                reasons.append(f"PSI[{worst}]={psi_max:.3f} > warn {self.psi_warn}")

        return DriftVerdict(
            severity=severity,
            ic=ic,
            psi_max=psi_max,
            psi_worst_feature=worst,
            reasons=reasons,
        )


class ShapDriftDetector:
    """Structural drift: сравнивает live SHAP-importance с baseline (снятым с
    финальной tuned-модели ПОСЛЕ bulk-tune)."""

    def __init__(self, baseline_importance: dict | None = None):
        self.baseline_importance = dict(baseline_importance) if baseline_importance else None

    def set_baseline(self, importance: dict) -> None:
        self.baseline_importance = dict(importance)

    def compare(self, current_importance: dict) -> dict:
        if self.baseline_importance is None:
            raise ValueError(
                "baseline_importance не задан — снимите compute_shap_report с tuned-модели"
            )
        return shap_drift(self.baseline_importance, current_importance)
