"""Adversarial validation pre-freeze gate.

Гоняет adversarial_validation по каждой паре: учит классификатор отличать
раннюю эру данных от поздней по фичам. Высокий AUC = covariate-shift, топ-фичи
= кандидаты на исключение ДО единого bulk-tune (Фаза 3.6).

Запускать в окне подготовки к 3.6 (до freeze):
    python manage.py check_adversarial_validation
    python manage.py check_adversarial_validation --pairs BTC/USDT,ETH/USDT --strict
    python manage.py check_adversarial_validation --all --top 20

Фичи X практически инвариантны к горизонту (горизонт меняет target, не колонки),
поэтому X строится один раз на паре (--horizon, default 24h).
"""

from django.conf import settings
from django.core.management.base import BaseCommand

from crypto_analysis.management.commands._console import reconfigure_stdio
from crypto_analysis.management.commands.bulk_tune_all import _prepare_xy
from crypto_analysis.ml_models.adversarial_validation import (
    MODERATE_MAX_AUC,
    STATIONARY_MAX_AUC,
    adversarial_validation,
)
from crypto_analysis.ml_models.hyperparams_tuner import (
    load_and_preprocess_data_by_currency,
)
from crypto_analysis.symbols import to_underscore


class Command(BaseCommand):
    help = "Adversarial validation (covariate-shift детектор) по парам перед bulk-tune"

    def add_arguments(self, parser):
        parser.add_argument(
            "--pairs",
            type=str,
            default="",
            help="Пары через запятую (default: SIGNAL_PAIRS — BTC/ETH/SOL).",
        )
        parser.add_argument(
            "--all",
            action="store_true",
            help="Все CRYPTOPAIRS (21) вместо SIGNAL_PAIRS.",
        )
        parser.add_argument(
            "--horizon",
            type=str,
            default="24h",
            help="Горизонт для построения X (default 24h; фичи горизонт-инвариантны).",
        )
        parser.add_argument(
            "--test-frac",
            type=float,
            default=0.30,
            help="Доля поздних строк, помечаемых test-эрой (default 0.30).",
        )
        parser.add_argument(
            "--top",
            type=int,
            default=15,
            help="Сколько топ-дискриминаторов показывать (default 15).",
        )
        parser.add_argument(
            "--exclude",
            type=str,
            default="",
            help="Префиксы колонок для исключения через запятую (напр. "
            "date_numeric,news_hour_numeric — монотонные time-прокси, "
            "дающие тривиальный AUC=1.0). Показывает остаточный сдвиг.",
        )
        parser.add_argument(
            "--strict",
            action="store_true",
            help="Exit code 1 при strong_shift хотя бы у одной пары (для pre-gate).",
        )

    def handle(self, *args, **options):
        reconfigure_stdio()

        if options["pairs"]:
            pairs = [p.strip() for p in options["pairs"].split(",") if p.strip()]
        elif options["all"]:
            pairs = list(getattr(settings, "CRYPTOPAIRS", []))
        else:
            pairs = list(getattr(settings, "SIGNAL_PAIRS", ["BTC/USDT", "ETH/USDT", "SOL/USDT"]))

        horizon = options["horizon"]
        test_frac = options["test_frac"]
        top_k = options["top"]
        exclude_cols = tuple(c.strip() for c in options["exclude"].split(",") if c.strip())

        self.stdout.write(
            self.style.SUCCESS(
                f"Adversarial validation: {len(pairs)} пар, horizon={horizon}, "
                f"test_frac={test_frac}. AUC≤{STATIONARY_MAX_AUC}=stationary, "
                f"≤{MODERATE_MAX_AUC}=moderate, >{MODERATE_MAX_AUC}=strong_shift."
            )
        )

        data_by_currency = load_and_preprocess_data_by_currency(pairs=pairs)

        results = {}
        strong = []
        for pair in pairs:
            safe_pair = to_underscore(pair)
            key = pair if pair in data_by_currency else safe_pair
            if key not in data_by_currency:
                self.stdout.write(self.style.WARNING(f"Нет данных для {pair}, пропуск"))
                continue
            try:
                X, _y = _prepare_xy(data_by_currency[key], pair, horizon)
            except Exception as exc:
                self.stdout.write(self.style.ERROR(f"{pair}: подготовка X упала: {exc}"))
                continue

            res = adversarial_validation(
                X,
                test_frac=test_frac,
                top_k=top_k,
                exclude_cols=exclude_cols,
            )
            results[pair] = res

            style = self.style.SUCCESS
            if res.verdict == "strong_shift":
                style = self.style.ERROR
                strong.append(pair)
            elif res.verdict in ("moderate_shift", "insufficient"):
                style = self.style.WARNING

            auc_s = f"{res.auc:.4f}" if res.auc == res.auc else "nan"
            self.stdout.write(
                style(
                    f"\n{pair}: AUC={auc_s} [{res.verdict}] "
                    f"(rows={res.n_rows}, features={res.n_features})"
                    + (f" — {res.note}" if res.note else "")
                )
            )
            if res.top_features and res.verdict != "stationary":
                self.stdout.write("  Топ-дискриминаторы (кандидаты на исключение/нейтрализацию):")
                for name, imp in res.top_features:
                    self.stdout.write(f"    {imp:7.4f}  {name}")

        self.stdout.write("\n" + "=" * 60)
        if not results:
            self.stdout.write(self.style.ERROR("Ни одной пары не обработано."))
            raise SystemExit(1 if options["strict"] else 0)

        stationary = [p for p, r in results.items() if r.verdict == "stationary"]
        self.stdout.write(
            self.style.SUCCESS(f"Итог: {len(stationary)}/{len(results)} пар стационарны.")
        )
        if strong:
            self.stdout.write(self.style.ERROR(f"STRONG SHIFT: {strong}"))

        if options["strict"] and strong:
            raise SystemExit(1)
