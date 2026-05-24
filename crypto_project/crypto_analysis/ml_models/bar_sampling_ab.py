"""
Phase 3.0.C — A/B harness для сравнения схем сэмплирования bar'ов.

Сравниваем 3 ветки на одинаковом walk-forward сетапе:

* **time** — текущий baseline (1h time bars из unified_dataframe).
* **time_fracdiff** — те же 1h bars, но с включённым ENABLE_FRACTIONAL_DIFF
  (Phase 3.0.A — fractional differentiation).
* **dollar** — dollar bars построенные из TradeAggregate
  (Phase 3.0.B — alternative bar sampling).

Архитектура:

* Чистая Python-функция ``run_ab_comparison(...)`` — её гоняет и
  management command, и тесты.
* Trainer/feature-engineer pluggable через factory-параметры —
  тесты передают lightweight mocks, production использует реальный
  ``WalkForwardTrainer``.
* Отчёт строится отдельной функцией ``format_report(...)`` (JSON +
  human-readable markdown), что облегчает unit-тесты структуры
  отчёта без запуска реального обучения.
"""
from __future__ import annotations

import dataclasses
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Optional, Protocol

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────
# Result types
# ──────────────────────────────────────────────────────────────────────

@dataclass
class BranchResult:
    """Метрики одной ветки (time / time_fracdiff / dollar)."""
    branch: str
    currency: str
    n_bars: int
    n_features: int
    f1_weighted: Optional[float] = None
    accuracy: Optional[float] = None
    information_coefficient: Optional[float] = None
    sharpe_oos: Optional[float] = None
    cscv_overfit_probability: Optional[float] = None
    gate_passed: Optional[bool] = None
    elapsed_sec: float = 0.0
    error: Optional[str] = None


@dataclass
class PairComparison:
    """Сравнение всех веток для одной валютной пары."""
    currency: str
    branches: list[BranchResult] = field(default_factory=list)
    winner: Optional[str] = None
    winner_reason: Optional[str] = None

    def pick_winner(self, primary: str = "f1_weighted") -> None:
        """
        Выбрать winner по ``primary`` метрике. Tie-breaker: меньшая
        cscv_overfit_probability. Errors / None метрики игнорируются.
        """
        candidates = [b for b in self.branches if b.error is None]
        if not candidates:
            self.winner = None
            self.winner_reason = "all branches failed"
            return

        def key(b: BranchResult) -> tuple[float, float]:
            primary_val = getattr(b, primary, None)
            primary_val = -1e9 if primary_val is None else primary_val
            cscv = b.cscv_overfit_probability
            cscv = 1.0 if cscv is None else cscv
            # Сортировка: больший primary, меньший cscv
            return (-primary_val, cscv)

        candidates.sort(key=key)
        best = candidates[0]
        self.winner = best.branch
        self.winner_reason = (
            f"{primary}={getattr(best, primary):.4f} "
            f"(cscv={best.cscv_overfit_probability})"
        )


# ──────────────────────────────────────────────────────────────────────
# Protocols / factories — позволяют тестам передавать mocks
# ──────────────────────────────────────────────────────────────────────

class FeaturePipeline(Protocol):
    """
    Должен принимать сырой OHLCV-DataFrame (колонки close_price/...)
    и вернуть (X_features, y_target) DataFrame/Series для обучения.
    """
    def __call__(
        self,
        df: pd.DataFrame,
        *,
        with_fracdiff: bool,
    ) -> tuple[pd.DataFrame, pd.Series]: ...


class WfTrainer(Protocol):
    """Запускает walk-forward и возвращает dict с метриками."""
    def __call__(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        currency: str,
        horizon: str,
    ) -> dict: ...


# ──────────────────────────────────────────────────────────────────────
# Branch evaluator
# ──────────────────────────────────────────────────────────────────────

def evaluate_branch(
    branch: str,
    currency: str,
    bars_df: pd.DataFrame,
    feature_pipeline: FeaturePipeline,
    wf_trainer: WfTrainer,
    horizon: str = "24h",
    with_fracdiff: bool = False,
) -> BranchResult:
    """
    Прогнать одну ветку: feature engineering → WF training → метрики.
    Полностью изолирует исключения, чтобы один проблемный branch не
    ломал весь сравнительный прогон.
    """
    import time as _time
    start = _time.time()

    if bars_df is None or bars_df.empty:
        return BranchResult(
            branch=branch, currency=currency,
            n_bars=0, n_features=0, error="empty bars_df",
        )

    try:
        X, y = feature_pipeline(bars_df, with_fracdiff=with_fracdiff)
    except Exception as exc:
        return BranchResult(
            branch=branch, currency=currency,
            n_bars=len(bars_df), n_features=0,
            error=f"feature_pipeline failed: {exc}",
            elapsed_sec=round(_time.time() - start, 2),
        )

    if X is None or len(X) == 0:
        return BranchResult(
            branch=branch, currency=currency,
            n_bars=len(bars_df), n_features=0,
            error="feature_pipeline produced empty X",
            elapsed_sec=round(_time.time() - start, 2),
        )

    try:
        metrics = wf_trainer(X, y, currency=currency, horizon=horizon)
    except Exception as exc:
        return BranchResult(
            branch=branch, currency=currency,
            n_bars=len(bars_df), n_features=X.shape[1],
            error=f"wf_trainer failed: {exc}",
            elapsed_sec=round(_time.time() - start, 2),
        )

    elapsed = round(_time.time() - start, 2)
    return BranchResult(
        branch=branch,
        currency=currency,
        n_bars=len(bars_df),
        n_features=X.shape[1],
        f1_weighted=_safe_float(metrics.get("f1_weighted")),
        accuracy=_safe_float(metrics.get("accuracy")),
        information_coefficient=_safe_float(metrics.get("information_coefficient")),
        sharpe_oos=_safe_float(metrics.get("sharpe_oos")),
        cscv_overfit_probability=_safe_float(metrics.get("cscv_overfit_probability")),
        gate_passed=metrics.get("gate_passed"),
        elapsed_sec=elapsed,
    )


def _safe_float(x) -> Optional[float]:
    if x is None:
        return None
    try:
        val = float(x)
        if np.isnan(val) or np.isinf(val):
            return None
        return val
    except (TypeError, ValueError):
        return None


# ──────────────────────────────────────────────────────────────────────
# Comparison orchestrator
# ──────────────────────────────────────────────────────────────────────

def run_ab_comparison(
    currencies: Iterable[str],
    bars_loader: Callable[[str, str], pd.DataFrame],
    feature_pipeline: FeaturePipeline,
    wf_trainer: WfTrainer,
    horizon: str = "24h",
    branches: Iterable[str] = ("time", "time_fracdiff", "dollar"),
    primary_metric: str = "f1_weighted",
) -> list[PairComparison]:
    """
    Полный A/B-прогон по списку currencies.

    Args:
        currencies: список currency-кодов в slash-формате (BTC/USDT).
        bars_loader: callable(currency, branch_name) → bars DataFrame.
            Обычно time-ветка возвращает `unified_dataframe`,
            dollar-ветка — bars из ``load_dollar_bars_df`` или
            ``build_alt_bars_from_aggregates``.
        feature_pipeline / wf_trainer: production реализации
            или mocks для тестов.
        primary_metric: по какой метрике выбирать winner.
    """
    results: list[PairComparison] = []
    for currency in currencies:
        comp = PairComparison(currency=currency)
        logger.info("AB comparison for %s — %d branches", currency, len(list(branches)))
        for branch in branches:
            try:
                bars = bars_loader(currency, branch)
            except Exception as exc:
                comp.branches.append(BranchResult(
                    branch=branch, currency=currency, n_bars=0, n_features=0,
                    error=f"bars_loader failed: {exc}",
                ))
                continue

            with_fd = (branch == "time_fracdiff")
            result = evaluate_branch(
                branch=branch,
                currency=currency,
                bars_df=bars,
                feature_pipeline=feature_pipeline,
                wf_trainer=wf_trainer,
                horizon=horizon,
                with_fracdiff=with_fd,
            )
            comp.branches.append(result)

        comp.pick_winner(primary=primary_metric)
        results.append(comp)

    return results


# ──────────────────────────────────────────────────────────────────────
# Report formatters
# ──────────────────────────────────────────────────────────────────────

def to_json_payload(
    results: list[PairComparison],
    extras: Optional[dict] = None,
) -> dict:
    payload = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "phase": "3.0.C",
        "pairs": [],
    }
    if extras:
        payload["extras"] = extras
    for comp in results:
        payload["pairs"].append({
            "currency": comp.currency,
            "winner": comp.winner,
            "winner_reason": comp.winner_reason,
            "branches": [dataclasses.asdict(b) for b in comp.branches],
        })
    return payload


def to_markdown(
    results: list[PairComparison],
    extras: Optional[dict] = None,
) -> str:
    lines: list[str] = []
    lines.append("# Phase 3.0 — Bar Sampling A/B Comparison Report")
    lines.append("")
    lines.append(f"Generated: {datetime.now(tz=timezone.utc).isoformat()}")
    if extras:
        lines.append("")
        lines.append("**Extras:**")
        for k, v in extras.items():
            lines.append(f"- `{k}` = `{v}`")
    lines.append("")

    for comp in results:
        lines.append(f"## {comp.currency}")
        winner = comp.winner or "—"
        reason = comp.winner_reason or ""
        lines.append(f"- **Winner:** `{winner}` ({reason})")
        lines.append("")
        lines.append(
            "| Branch | Bars | Feats | F1w | Acc | IC | Sharpe | CSCV | Gate | "
            "Elapsed (s) | Error |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---|")
        for b in comp.branches:
            lines.append(
                f"| {b.branch} | {b.n_bars} | {b.n_features} | "
                f"{_fmt(b.f1_weighted)} | {_fmt(b.accuracy)} | "
                f"{_fmt(b.information_coefficient)} | {_fmt(b.sharpe_oos)} | "
                f"{_fmt(b.cscv_overfit_probability)} | "
                f"{'✅' if b.gate_passed else ('❌' if b.gate_passed is False else '—')} | "
                f"{b.elapsed_sec} | {b.error or ''} |"
            )
        lines.append("")
    return "\n".join(lines)


def _fmt(v: Optional[float]) -> str:
    if v is None:
        return "—"
    return f"{v:.4f}"


def save_report(
    results: list[PairComparison],
    output_dir: str | Path,
    filename_stem: Optional[str] = None,
    extras: Optional[dict] = None,
) -> tuple[Path, Path]:
    """
    Сохранить JSON + markdown в ``output_dir``. Возвращает пути к обоим
    файлам.
    """
    p = Path(output_dir)
    p.mkdir(parents=True, exist_ok=True)
    if filename_stem is None:
        filename_stem = "bar_sampling_ab_" + datetime.now(tz=timezone.utc).strftime(
            "%Y%m%d_%H%M%S"
        )
    json_path = p / f"{filename_stem}.json"
    md_path = p / f"{filename_stem}.md"
    payload = to_json_payload(results, extras=extras)
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(to_markdown(results, extras=extras), encoding="utf-8")
    return json_path, md_path


# ──────────────────────────────────────────────────────────────────────
# Default production pipeline & trainer
# ──────────────────────────────────────────────────────────────────────

def default_feature_pipeline(
    df: pd.DataFrame,
    *,
    with_fracdiff: bool,
    horizon: str = "24h",
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Production feature pipeline:

    1. Прогоняет ``FeatureEngineer.engineer_features`` с/без
       ENABLE_FRACTIONAL_DIFF (override через env).
    2. Строит path-aware target тем же способом, что и
       walk_forward_backtest._prepare_data:
       LONG если path PnL >= +fee, SHORT если <= -fee, иначе FLAT.

    На выходе:
        X — DataFrame только с numeric features
        y — Series int64 ∈ {0, 1, 2} (SHORT/HOLD/LONG)
    """
    import os as _os
    from crypto_analysis.ml_models.feature_engineering import FeatureEngineer

    prev = _os.environ.get("ENABLE_FRACTIONAL_DIFF")
    try:
        _os.environ["ENABLE_FRACTIONAL_DIFF"] = "1" if with_fracdiff else "0"
        fe = FeatureEngineer()
        df_fe = fe.engineer_features(df.copy())
    finally:
        if prev is None:
            _os.environ.pop("ENABLE_FRACTIONAL_DIFF", None)
        else:
            _os.environ["ENABLE_FRACTIONAL_DIFF"] = prev

    y = _build_target(df_fe, horizon=horizon)

    drop_cols = {
        "target", "cryptocurrency", "series", "symbol", "date",
        "news_hour", "chunk_id", "has_gap",
    }
    feature_cols = [
        c for c in df_fe.columns
        if c not in drop_cols and pd.api.types.is_numeric_dtype(df_fe[c])
    ]
    X = df_fe[feature_cols].copy()

    # Filter rows where target undefined (warm-up at the tail)
    valid = ~y.isna()
    return X.loc[valid].reset_index(drop=True), y.loc[valid].astype(int).reset_index(drop=True)


def _build_target(df: pd.DataFrame, horizon: str = "24h") -> pd.Series:
    """
    Простая path-aware label: за следующие N баров после i ищем
    первый барьер. LONG=2, FLAT=1, SHORT=0.
    """
    from crypto_analysis.trading.strategy_config import (
        ADAPTIVE_SL_MULTIPLIERS, ADAPTIVE_TP_MULTIPLIERS,
        ADAPTIVE_SL_MIN, ADAPTIVE_SL_MAX,
        ADAPTIVE_TP_MIN, ADAPTIVE_TP_MAX,
        MAX_HOLDING_PERIODS, DEFAULT_SLIPPAGE, TAKER_FEE,
    )
    max_hold = MAX_HOLDING_PERIODS.get(horizon, 36)
    sl_mult = ADAPTIVE_SL_MULTIPLIERS.get("very_strong", 3.0)
    tp_mult = ADAPTIVE_TP_MULTIPLIERS.get("very_strong", 2.0)
    fee_rt = TAKER_FEE * 2 + DEFAULT_SLIPPAGE * 2

    close = df["close_price"].to_numpy(dtype=np.float64)
    high = df["high_price"].to_numpy(dtype=np.float64)
    low = df["low_price"].to_numpy(dtype=np.float64)
    n = close.shape[0]

    # ATR(14) simple
    high_low = np.abs(high - low)
    high_close = np.empty(n); high_close[0] = high_low[0]
    low_close = np.empty(n); low_close[0] = high_low[0]
    high_close[1:] = np.abs(high[1:] - close[:-1])
    low_close[1:] = np.abs(low[1:] - close[:-1])
    tr = np.maximum(high_low, np.maximum(high_close, low_close))
    atr = pd.Series(tr).rolling(14, min_periods=1).mean().to_numpy()

    y = np.full(n, np.nan)
    for i in range(n - 1):
        if close[i] <= 0 or atr[i] <= 0 or np.isnan(atr[i]):
            continue
        sl_pct = float(np.clip(atr[i] * sl_mult / close[i],
                               ADAPTIVE_SL_MIN, ADAPTIVE_SL_MAX))
        tp_pct = float(np.clip(atr[i] * tp_mult / close[i],
                               ADAPTIVE_TP_MIN, ADAPTIVE_TP_MAX))
        end = min(i + max_hold, n)
        # LONG: TP first → LONG; SL first → not LONG
        sl_l = close[i] * (1 - sl_pct)
        tp_l = close[i] * (1 + tp_pct)
        sl_s = close[i] * (1 + sl_pct)
        tp_s = close[i] * (1 - tp_pct)

        long_result = 1
        short_result = 1
        for j in range(i + 1, end):
            if low[j] <= sl_l:
                long_result = 0; break
            if high[j] >= tp_l:
                long_result = 2 if (tp_pct - fee_rt) > 0 else 1
                break
        for j in range(i + 1, end):
            if high[j] >= sl_s:
                short_result = 0; break
            if low[j] <= tp_s:
                short_result = 2 if (tp_pct - fee_rt) > 0 else 1
                break

        # Combine: prefer winning side; ties → FLAT
        if long_result == 2 and short_result != 2:
            y[i] = 2
        elif short_result == 2 and long_result != 2:
            y[i] = 0
        else:
            y[i] = 1
    return pd.Series(y, index=df.index)


__all__ = [
    "BranchResult",
    "PairComparison",
    "evaluate_branch",
    "run_ab_comparison",
    "to_json_payload",
    "to_markdown",
    "save_report",
    "default_feature_pipeline",
]
