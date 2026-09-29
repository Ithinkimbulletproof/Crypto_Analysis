from pathlib import Path

import pandas as pd
from django.core.management.base import BaseCommand

from crypto_analysis.trading.attempt_log import VALIDATED_OUTCOMES as ATTEMPT_VALIDATED_OUTCOMES

DEFAULT_CSV = Path("predictions") / "prediction_attempts.csv"

# Исходы, при которых строка журнала считается проверенной, объявлены один
# раз в схеме журнала (trading/attempt_log.py) — здесь только реэкспорт под
# прежним именем.
VALIDATED_OUTCOMES = ATTEMPT_VALIDATED_OUTCOMES


def _to_dt(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce", utc=True, format="mixed")


def _safe_num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


class Command(BaseCommand):
    help = "Анализ prediction_attempts.csv: качество сигналов и авто-пороги."

    def add_arguments(self, parser):
        parser.add_argument(
            "--csv-path",
            default=str(DEFAULT_CSV),
            help="Путь к prediction_attempts.csv",
        )
        parser.add_argument(
            "--require-passed-filters",
            action="store_true",
            default=False,
            help="Учитывать только записи с passed_filters=1",
        )
        parser.add_argument(
            "--days",
            type=int,
            default=0,
            help="Ограничить анализ последними N днями (0 = весь файл)",
        )
        parser.add_argument(
            "--daily",
            action="store_true",
            default=False,
            help="Короткий ежедневный отчёт (последние 3 дня + рекомендации).",
        )

    def handle(self, *args, **options):
        csv_path = Path(options["csv_path"])
        require_passed = bool(options["require_passed_filters"])
        days = int(options["days"] or 0)
        daily = bool(options["daily"])
        if daily and days == 0:
            days = 3

        if not csv_path.exists():
            self.stdout.write(self.style.WARNING(f"Файл не найден: {csv_path}"))
            return

        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            self.stdout.write(self.style.ERROR(f"Ошибка чтения {csv_path}: {e}"))
            return

        if df.empty:
            self.stdout.write(self.style.WARNING("CSV пустой."))
            return

        for c in ("created_at", "validated_at"):
            if c in df.columns:
                df[c] = _to_dt(df[c])

        if "confidence" in df.columns:
            df["confidence"] = _safe_num(df["confidence"])
        if "virtual_pnl" in df.columns:
            df["virtual_pnl"] = _safe_num(df["virtual_pnl"])

        if days > 0 and "created_at" in df.columns:
            cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)
            df = df[df["created_at"] >= cutoff].copy()
            if df.empty:
                self.stdout.write(self.style.WARNING("После фильтра по дате данных нет."))
                return

        directional = df[df.get("signal", "").isin(["LONG", "SHORT"])].copy()
        if require_passed and "passed_filters" in directional.columns:
            directional = directional[_safe_num(directional["passed_filters"]).fillna(0) == 1]

        validated = directional[
            directional.get("outcome", "").astype(str).isin(VALIDATED_OUTCOMES)
            & directional["virtual_pnl"].notna()
        ].copy()

        self._print_overview(df, directional, validated)
        if validated.empty:
            self.stdout.write(self.style.WARNING("Провалидированных directional-записей пока нет."))
            return

        self._print_by_signal(validated)
        self._print_by_strength(validated)
        self._print_by_source(validated)
        self._print_by_gate_reason(df)
        self._print_by_hmm(validated)
        self._print_by_regime(validated)
        self._print_by_currency(validated)
        self._print_recommendations(validated)

    def _print_overview(
        self, full_df: pd.DataFrame, directional: pd.DataFrame, validated: pd.DataFrame
    ) -> None:
        pending_36h = 0
        if "created_at" in full_df.columns and "validated_at" in full_df.columns:
            cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=36)
            pending_36h = int(
                ((full_df["created_at"] <= cutoff) & full_df["validated_at"].isna()).sum()
            )

        self.stdout.write("\n=== OVERVIEW ===")
        self.stdout.write(f"rows_total:        {len(full_df)}")
        self.stdout.write(f"rows_directional:  {len(directional)}")
        self.stdout.write(f"rows_validated:    {len(validated)}")
        self.stdout.write(f"pending_36h:       {pending_36h}")

    def _print_by_signal(self, validated: pd.DataFrame) -> None:
        grp = (
            validated.groupby("signal")
            .agg(
                trades=("virtual_pnl", "size"),
                win_rate=("virtual_pnl", lambda s: float((s > 0).mean() * 100)),
                avg_pnl=("virtual_pnl", "mean"),
                pf=(
                    "virtual_pnl",
                    lambda s: (
                        float(s[s > 0].sum() / abs(s[s < 0].sum()))
                        if (s < 0).any()
                        else float("inf")
                    ),
                ),
            )
            .sort_values("avg_pnl", ascending=False)
        )
        self.stdout.write("\n=== BY SIGNAL ===")
        self.stdout.write(grp.round(3).to_string())

    def _print_by_strength(self, validated: pd.DataFrame) -> None:
        if "signal_strength" not in validated.columns:
            return
        grp = (
            validated.groupby(["signal", "signal_strength"])
            .agg(
                trades=("virtual_pnl", "size"),
                win_rate=("virtual_pnl", lambda s: float((s > 0).mean() * 100)),
                avg_pnl=("virtual_pnl", "mean"),
            )
            .sort_values("avg_pnl", ascending=False)
        )
        self.stdout.write("\n=== BY SIGNAL/STRENGTH ===")
        self.stdout.write(grp.round(3).to_string())

    def _print_by_source(self, validated: pd.DataFrame) -> None:
        if "source" not in validated.columns:
            return
        grp = (
            validated.groupby("source")
            .agg(
                trades=("virtual_pnl", "size"),
                win_rate=("virtual_pnl", lambda s: float((s > 0).mean() * 100)),
                avg_pnl=("virtual_pnl", "mean"),
            )
            .sort_values("avg_pnl", ascending=False)
        )
        self.stdout.write("\n=== BY SOURCE ===")
        self.stdout.write(grp.round(3).to_string())

    def _print_by_gate_reason(self, full_df: pd.DataFrame) -> None:
        if "gate_reason" not in full_df.columns:
            return
        gate = full_df[full_df["gate_reason"].astype(str).str.len() > 0]
        if gate.empty:
            return
        counts = gate["gate_reason"].value_counts().head(12)
        self.stdout.write("\n=== TOP GATE REASONS ===")
        self.stdout.write(counts.to_string())

    def _print_by_hmm(self, validated: pd.DataFrame) -> None:
        if "hmm_state" not in validated.columns:
            return
        hmm = _safe_num(validated["hmm_state"]).fillna(-999).astype(int)
        grp = (
            validated.assign(hmm_state=hmm)
            .groupby("hmm_state")
            .agg(
                trades=("virtual_pnl", "size"),
                win_rate=("virtual_pnl", lambda s: float((s > 0).mean() * 100)),
                avg_pnl=("virtual_pnl", "mean"),
            )
            .sort_values("avg_pnl", ascending=False)
        )
        self.stdout.write("\n=== BY HMM STATE ===")
        self.stdout.write(grp.round(3).to_string())

    def _print_by_regime(self, validated: pd.DataFrame) -> None:
        if "market_regime" not in validated.columns:
            return
        grp = (
            validated.groupby("market_regime")
            .agg(
                trades=("virtual_pnl", "size"),
                win_rate=("virtual_pnl", lambda s: float((s > 0).mean() * 100)),
                avg_pnl=("virtual_pnl", "mean"),
            )
            .sort_values("avg_pnl", ascending=False)
        )
        self.stdout.write("\n=== BY MARKET REGIME ===")
        self.stdout.write(grp.round(3).to_string())

    def _print_by_currency(self, validated: pd.DataFrame) -> None:
        grp = validated.groupby("currency").agg(
            trades=("virtual_pnl", "size"),
            win_rate=("virtual_pnl", lambda s: float((s > 0).mean() * 100)),
            avg_pnl=("virtual_pnl", "mean"),
        )
        grp = grp[grp["trades"] >= 10].sort_values("avg_pnl", ascending=False)
        if grp.empty:
            return
        self.stdout.write("\n=== TOP/BOTTOM CURRENCIES (min 10 trades) ===")
        self.stdout.write("TOP 8:")
        self.stdout.write(grp.head(8).round(3).to_string())
        self.stdout.write("\nBOTTOM 8:")
        self.stdout.write(grp.tail(8).round(3).to_string())

    def _print_recommendations(self, validated: pd.DataFrame) -> None:
        def _floor_for(signal: str) -> float:
            d = validated[validated["signal"] == signal]
            if len(d) < 40:
                return 0.35
            winners = d[d["virtual_pnl"] > 0]["confidence"].dropna()
            if len(winners) < 10:
                return 0.35
            q = float(winners.quantile(0.35))
            return max(0.35, min(0.75, q))

        long_floor = _floor_for("LONG")
        short_floor = _floor_for("SHORT")

        self.stdout.write("\n=== AUTO-TUNING HINTS ===")
        self.stdout.write(f"min_conf_long_24h:  {long_floor:.3f}")
        self.stdout.write(f"min_conf_short_24h: {short_floor:.3f}")
        self.stdout.write(
            "Эти пороги должны быть близки к тому, что применяет live_monitor при старте."
        )
