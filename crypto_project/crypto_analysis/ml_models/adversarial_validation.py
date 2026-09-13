"""Adversarial validation — детектор covariate-shift ПЕРЕД feature freeze.

Классификатор учится отличать «ранний период» (train-эра) от «позднего»
(test-эра) по фичам. Идея:

* AUC ≈ 0.5 → распределение фич стабильно во времени (обучение репрезентативно
  для будущего).
* AUC заметно > 0.5 → между эрами есть систематический сдвиг; фичи с наибольшим
  вкладом в различение эр — кандидаты на исключение/нейтрализацию ДО единого
  bulk-tune (иначе модель выучит нестационарный артефакт).

Дополняет per-feature PSI (Фаза 3.7): PSI ловит одномерный сдвиг постфактум,
adversarial validation ловит МНОГОМЕРНЫЙ сдвиг и работает до тюна.

Это диагностика, а НЕ фича-блок: не входит в engineer_features / feature_registry
и не влияет на feature-freeze. Чистая функция над готовой X-матрицей.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

logger = logging.getLogger(__name__)

STATIONARY_MAX_AUC = 0.60
MODERATE_MAX_AUC = 0.75


@dataclass
class AdversarialResult:
    verdict: str
    auc: float
    n_rows: int
    n_features: int
    test_frac: float
    top_features: list = field(default_factory=list)
    note: str = ""

    def as_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "auc": self.auc,
            "n_rows": self.n_rows,
            "n_features": self.n_features,
            "test_frac": self.test_frac,
            "top_features": self.top_features,
            "note": self.note,
        }


def _verdict_for_auc(auc: float) -> str:
    if auc <= STATIONARY_MAX_AUC:
        return "stationary"
    if auc <= MODERATE_MAX_AUC:
        return "moderate_shift"
    return "strong_shift"


def adversarial_validation(
    X: pd.DataFrame,
    *,
    test_frac: float = 0.30,
    n_splits: int = 3,
    n_estimators: int = 120,
    max_rows: int = 60000,
    top_k: int = 15,
    exclude_cols: tuple = (),
    random_state: int = 42,
) -> AdversarialResult:
    """Гоняет adversarial validation на хронологически упорядоченной X-матрице.

    X — числовая feature-матрица (строки в хронологическом порядке; тот же
    формат, что кормит тюнер: NaN уже заполнены). Метку эры строим по позиции:
    последние ``test_frac`` строк = 1 (test-эра), остальные = 0 (train-эра).

    ``exclude_cols`` — префиксы имён колонок для исключения (напр. монотонные
    time-прокси date_numeric/news_hour_numeric, дающие тривиальный AUC=1.0);
    убрав их, видно ОСТАТОЧНЫЙ многомерный сдвиг.
    """
    if X is None or len(X) == 0:
        return AdversarialResult(
            "insufficient", float("nan"), 0, 0, test_frac, note="пустая X-матрица"
        )

    X_num = X.select_dtypes(include=[np.number]).copy()
    if exclude_cols:
        drop = [c for c in X_num.columns if any(str(c).startswith(p) for p in exclude_cols)]
        if drop:
            X_num = X_num.drop(columns=drop)
    X_num = X_num.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    # Константные колонки не несут сигнала о сдвиге и раздувают шум важностей.
    varying = X_num.columns[X_num.nunique(dropna=False) > 1]
    X_num = X_num[varying]

    n = len(X_num)
    n_features = X_num.shape[1]
    if n < 40 or n_features == 0:
        return AdversarialResult(
            "insufficient", float("nan"), n, n_features, test_frac, note="слишком мало строк/фич"
        )

    split = int(n * (1.0 - test_frac))
    if split < 2 or split > n - 2:
        return AdversarialResult(
            "insufficient",
            float("nan"),
            n,
            n_features,
            test_frac,
            note="вырожденный train/test split",
        )

    y_era = np.zeros(n, dtype=int)
    y_era[split:] = 1

    Xv = X_num.to_numpy()
    if n > max_rows:
        rng = np.random.RandomState(random_state)
        idx0 = np.where(y_era == 0)[0]
        idx1 = np.where(y_era == 1)[0]
        keep0 = rng.choice(idx0, size=int(max_rows * (1.0 - test_frac)), replace=False)
        keep1 = rng.choice(idx1, size=int(max_rows * test_frac), replace=False)
        keep = np.sort(np.concatenate([keep0, keep1]))
        Xv = Xv[keep]
        y_era = y_era[keep]
        n = len(y_era)

    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=None,
        min_samples_leaf=20,
        n_jobs=-1,
        class_weight="balanced",
        random_state=random_state,
    )

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    try:
        oof = cross_val_predict(clf, Xv, y_era, cv=cv, method="predict_proba", n_jobs=None)
        auc = float(roc_auc_score(y_era, oof[:, 1]))
    except Exception as exc:
        return AdversarialResult(
            "insufficient", float("nan"), n, n_features, test_frac, note=f"CV упал: {exc}"
        )

    clf.fit(Xv, y_era)
    importances = clf.feature_importances_
    order = np.argsort(importances)[::-1][:top_k]
    top_features = [(str(X_num.columns[i]), float(importances[i])) for i in order]

    result = AdversarialResult(
        verdict=_verdict_for_auc(auc),
        auc=auc,
        n_rows=n,
        n_features=n_features,
        test_frac=test_frac,
        top_features=top_features,
    )
    logger.info(
        "AdversarialValidation: AUC=%.4f (%s), rows=%d, features=%d",
        auc,
        result.verdict,
        n,
        n_features,
    )
    return result
