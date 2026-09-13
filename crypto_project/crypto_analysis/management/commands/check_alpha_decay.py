"""manage.py check_alpha_decay — мониторинг Alpha Decay & Drift (Фаза 3.7).

Performance drift на данных, доступных СЕЙЧАС (без live, без финальных tuned-моделей):
  * PSI — сдвиг распределения фич: baseline-окно vs recent-окно из
    data_exports/unified_data_<pair>.csv (нестационарные уровни отсеиваются, как в тюне).
  * IC — spearman(confidence, virtual_pnl) из prediction_attempts.csv (валидированные
    directional-попытки) + PELT change-point на скользящем IC.

Печатает отчёт и (--persist) пишет DriftEvent. Structural drift (SHAP-baseline) и
авто-halt в live — отдельные инкременты (ждут финальных tuned-моделей / live).

    manage.py check_alpha_decay                       # SIGNAL_PAIRS, отчёт без записи
    manage.py check_alpha_decay --persist             # + записать DriftEvent
    manage.py check_alpha_decay --pairs BTC/USDT --lookback-days 30
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from django.conf import settings
from django.core.management.base import BaseCommand

from crypto_analysis.ml_models.alpha_decay_monitor import (
    IC_STOP_BELOW,
    IC_WARN_BELOW,
    MIN_SAMPLES_IC,
    PSI_ALARM,
    PSI_BINS,
    PSI_WARN,
    AlphaDecayMonitor,
    detect_change_points,
    information_coefficient,
    population_stability_report,
    rolling_information_coefficient,
)
from crypto_analysis.ml_models.feature_freeze import FEATURE_FREEZE_VERSION
from crypto_analysis.ml_models.nonstationary_features import nonstationary_feature_columns
from crypto_analysis.models import DriftEvent
from crypto_analysis.symbols import to_slash, to_underscore
from crypto_analysis.trading.attempt_log import VALIDATED_OUTCOMES as ATTEMPT_VALIDATED_OUTCOMES

# Исходы, при которых строка журнала считается проверенной, объявлены один
# раз в схеме журнала (trading/attempt_log.py) — здесь только реэкспорт под
# прежним именем.
VALIDATED_OUTCOMES = ATTEMPT_VALIDATED_OUTCOMES

_NON_FEATURE = {
    "date",
    "series",
    "chunk_id",
    "target",
    "trend_strength",
    "market_regime",
    "close_price_1h",
    "close_price_24h",
    "news_hour",
    "news_hour_numeric",
    "date_numeric",
}
_IC_ROLL_WINDOW = MIN_SAMPLES_IC
PSI_MIN_BASELINE = 50
PSI_MIN_RECENT = 100


def _parse_dates(series: pd.Series) -> pd.Series:
    if np.issubdtype(series.dtype, np.number):
        return pd.to_datetime(series, unit="s", utc=True, errors="coerce")
    return pd.to_datetime(series, utc=True, errors="coerce", format="mixed")


def _psi_features(df: pd.DataFrame) -> list[str]:
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    nonstationary = set(nonstationary_feature_columns(numeric))
    return [c for c in numeric if c not in _NON_FEATURE and c not in nonstationary]


def _psi_severity(psi_max: float) -> str:
    if not np.isfinite(psi_max):
        return "ok"
    if psi_max > PSI_ALARM:
        return "alarm"
    if psi_max > PSI_WARN:
        return "warn"
    return "ok"


def _ic_severity(ic: float) -> str:
    if not np.isfinite(ic):
        return "ok"
    if ic < IC_STOP_BELOW:
        return "stop"
    if ic < IC_WARN_BELOW:
        return "warn"
    return "ok"


class Command(BaseCommand):
    help = "Мониторинг Alpha Decay & Drift (Фаза 3.7): PSI + IC + change-point."

    def add_arguments(self, parser):
        parser.add_argument(
            "--pairs", type=str, default="", help="Пары через запятую (default — SIGNAL_PAIRS)."
        )
        parser.add_argument("--horizon", type=str, default="24h")
        parser.add_argument(
            "--lookback-days",
            type=int,
            default=30,
            help="Recent-окно для PSI и фильтра IC-попыток.",
        )
        parser.add_argument(
            "--baseline-days",
            type=int,
            default=0,
            help="Ширина baseline-окна PSI (0 = вся история до recent).",
        )
        parser.add_argument("--data-dir", type=str, default="data_exports")
        parser.add_argument(
            "--attempts-csv", type=str, default=str(Path("predictions") / "prediction_attempts.csv")
        )
        parser.add_argument("--persist", action="store_true", help="Записать DriftEvent в БД.")

    def handle(self, *args, **options):
        pairs = [p.strip() for p in options["pairs"].split(",") if p.strip()]
        if not pairs:
            pairs = list(getattr(settings, "SIGNAL_PAIRS", ["BTC/USDT", "ETH/USDT", "SOL/USDT"]))
        horizon = options["horizon"]
        lookback = int(options["lookback_days"])
        baseline_days = int(options["baseline_days"])
        data_dir = Path(options["data_dir"])
        persist = bool(options["persist"])

        attempts = self._load_attempts(Path(options["attempts_csv"]))

        self.stdout.write(
            self.style.SUCCESS(
                f"=== Alpha Decay & Drift (v{FEATURE_FREEZE_VERSION}, horizon={horizon}, "
                f"lookback={lookback}d, persist={persist}) ==="
            )
        )

        total_events = 0
        for pair in pairs:
            psi = self._psi_for_pair(pair, data_dir, lookback, baseline_days)
            ic = self._ic_for_pair(pair, attempts, lookback)
            psi_report = psi["report"] if psi else None
            ic_value = ic["ic"] if ic else None

            verdict = AlphaDecayMonitor().evaluate(ic=ic_value, psi_report=psi_report)
            self._print_pair(pair, psi, ic, verdict)

            if persist:
                total_events += self._persist(pair, horizon, psi, ic)

        if persist:
            self.stdout.write(self.style.SUCCESS(f"Записано DriftEvent: {total_events}"))

    def _load_attempts(self, path: Path):
        if not path.exists():
            self.stdout.write(self.style.WARNING(f"IC пропущен: нет {path}"))
            return None
        try:
            df = pd.read_csv(path, low_memory=False)
        except Exception as exc:
            self.stdout.write(self.style.WARNING(f"IC пропущен: ошибка чтения {path}: {exc}"))
            return None
        if df.empty or "currency" not in df.columns:
            return None
        if "created_at" in df.columns:
            df["created_at"] = _parse_dates(df["created_at"])
        for col in ("confidence", "virtual_pnl"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    def _psi_for_pair(self, pair, data_dir, lookback, baseline_days):
        safe = to_underscore(pair)
        path = data_dir / f"unified_data_{safe}.csv"
        if not path.exists():
            return None
        df = pd.read_csv(path, low_memory=False)
        if df.empty or "date" not in df.columns:
            return None
        df["date"] = _parse_dates(df["date"])
        df = df.dropna(subset=["date"]).sort_values("date")
        if df.empty:
            return None
        recent_start = df["date"].max() - pd.Timedelta(days=lookback)
        recent = df[df["date"] >= recent_start]
        baseline = df[df["date"] < recent_start]
        if baseline_days > 0:
            baseline = baseline[baseline["date"] >= recent_start - pd.Timedelta(days=baseline_days)]
        if len(recent) < PSI_MIN_RECENT or len(baseline) < PSI_MIN_BASELINE:
            return None
        features = [
            f
            for f in _psi_features(df)
            if baseline[f].std(skipna=True) > 1e-9 and baseline[f].nunique(dropna=True) >= PSI_BINS
        ]
        if not features:
            return None
        report = population_stability_report(baseline[features], recent[features], features)
        return {
            "report": report,
            "window_start": recent_start,
            "window_end": df["date"].max(),
            "n_recent": len(recent),
            "n_baseline": len(baseline),
        }

    def _ic_for_pair(self, pair, attempts, lookback):
        if attempts is None:
            return None
        forms = {pair, to_underscore(pair), to_slash(pair)}
        sub = attempts[attempts["currency"].astype(str).isin(forms)].copy()
        sub = sub[sub.get("signal", "").astype(str).isin(["LONG", "SHORT"])]
        sub = sub[sub.get("outcome", "").astype(str).isin(VALIDATED_OUTCOMES)]
        sub = sub[sub["virtual_pnl"].notna() & sub["confidence"].notna()]
        if "created_at" in sub.columns:
            sub = sub.dropna(subset=["created_at"]).sort_values("created_at")
            cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=lookback)
            sub = sub[sub["created_at"] >= cutoff]
        if len(sub) < MIN_SAMPLES_IC:
            return {"ic": float("nan"), "n": len(sub), "change_points": []}
        conf = sub["confidence"].to_numpy()
        pnl = sub["virtual_pnl"].to_numpy()
        ic = information_coefficient(conf, pnl)
        change_points: list[int] = []
        if len(sub) >= 2 * _IC_ROLL_WINDOW:
            roll = rolling_information_coefficient(conf, pnl, window=_IC_ROLL_WINDOW).dropna()
            change_points = detect_change_points(roll.to_numpy())
        return {
            "ic": ic,
            "n": len(sub),
            "change_points": change_points,
            "window_end": sub["created_at"].max() if "created_at" in sub.columns else None,
        }

    def _print_pair(self, pair, psi, ic, verdict):
        psi_txt = "нет CSV"
        if psi:
            r = psi["report"]
            psi_txt = (
                f"PSI[{r['worst']}]={r['max']:.3f} (recent={psi['n_recent']})"
                if np.isfinite(r["max"])
                else "PSI=n/a"
            )
        ic_txt = "нет attempts"
        if ic:
            ic_txt = (
                f"IC={ic['ic']:.4f} (n={ic['n']})"
                if np.isfinite(ic["ic"])
                else f"IC=n/a (n={ic['n']})"
            )
            if ic["change_points"]:
                ic_txt += f" change-points={ic['change_points']}"
        style = (
            self.style.ERROR
            if verdict.severity.value in ("alarm", "stop")
            else (self.style.WARNING if verdict.severity.value == "warn" else self.style.SUCCESS)
        )
        self.stdout.write(style(f"  {pair:10} [{verdict.severity.value:5}] {psi_txt} | {ic_txt}"))
        for reason in verdict.reasons:
            self.stdout.write(f"         - {reason}")

    def _persist(self, pair, horizon, psi, ic):
        n = 0
        if psi and np.isfinite(psi["report"]["max"]):
            r = psi["report"]
            sev = _psi_severity(r["max"])
            DriftEvent.objects.create(
                drift_type="psi_shift",
                severity=sev,
                symbol=pair,
                horizon=horizon,
                feature=r["worst"] or "",
                metric_value=float(r["max"]),
                threshold=PSI_ALARM if sev == "alarm" else PSI_WARN,
                n_samples=psi["n_recent"],
                window_start=psi["window_start"],
                window_end=psi["window_end"],
                model_version=FEATURE_FREEZE_VERSION,
                details={
                    "per_feature": {
                        k: round(float(v), 4) for k, v in r["per_feature"].items() if np.isfinite(v)
                    }
                },
            )
            n += 1
        if ic and np.isfinite(ic["ic"]):
            sev = _ic_severity(ic["ic"])
            DriftEvent.objects.create(
                drift_type="ic_decay",
                severity=sev,
                symbol=pair,
                horizon=horizon,
                metric_value=float(ic["ic"]),
                threshold=IC_STOP_BELOW if sev == "stop" else IC_WARN_BELOW,
                n_samples=ic["n"],
                window_end=ic.get("window_end"),
                model_version=FEATURE_FREEZE_VERSION,
                details={"source": "prediction_attempts:confidence~virtual_pnl"},
            )
            n += 1
            for cp in ic["change_points"]:
                DriftEvent.objects.create(
                    drift_type="change_point",
                    severity="warn",
                    symbol=pair,
                    horizon=horizon,
                    metric_value=float(cp),
                    n_samples=ic["n"],
                    model_version=FEATURE_FREEZE_VERSION,
                    details={"index": int(cp), "on": "rolling_ic"},
                )
                n += 1
        return n
