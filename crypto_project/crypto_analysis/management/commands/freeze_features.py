"""manage.py freeze_features — снять/проверить Feature Freeze snapshot (Фаза 3.6).

Снимок = отсортированный список feature-колонок + SHA256, привязанный к
FEATURE_FREEZE_VERSION. Запускать ОДИН РАЗ перед первым bulk_tune_all
(или после осознанного bump версии).

  manage.py freeze_features            # создать snapshot, если его нет
  manage.py freeze_features --check     # только проверить (не создавать)
  manage.py freeze_features --force      # пересоздать snapshot принудительно
"""

from __future__ import annotations

from django.core.management.base import BaseCommand

from crypto_analysis.ml_models.feature_freeze import (
    FEATURE_FREEZE_VERSION,
    FeatureFreezeError,
    assert_feature_freeze,
    load_feature_snapshot,
    save_feature_snapshot,
    snapshot_path,
)


class Command(BaseCommand):
    help = "Создать/проверить Feature Freeze snapshot (Фаза 3.6)."

    def add_arguments(self, parser):
        parser.add_argument(
            "--check",
            action="store_true",
            help="Только проверить совпадение, не создавать snapshot.",
        )
        parser.add_argument(
            "--force", action="store_true", help="Пересоздать snapshot принудительно."
        )

    def handle(self, *args, **opts):
        version = FEATURE_FREEZE_VERSION
        self.stdout.write(f"FEATURE_FREEZE_VERSION = {version}")

        if opts["force"]:
            snap = save_feature_snapshot(version=version)
            self.stdout.write(
                self.style.SUCCESS(
                    f"Snapshot пересоздан: {snapshot_path(version)} "
                    f"({snap['n_features']} фич, hash={snap['hash'][:12]}…)"
                )
            )
            return

        if opts["check"]:
            try:
                assert_feature_freeze(version=version, autocreate=False)
            except FeatureFreezeError as exc:
                self.stderr.write(self.style.ERROR(str(exc)))
                raise SystemExit(3) from exc
            snap = load_feature_snapshot(version) or {}
            self.stdout.write(
                self.style.SUCCESS(
                    f"OK: схема совпадает со snapshot ({snap.get('n_features')} фич)."
                )
            )
            return

        existing = load_feature_snapshot(version)
        if existing is None:
            snap = save_feature_snapshot(version=version)
            self.stdout.write(
                self.style.SUCCESS(
                    f"Snapshot создан: {snapshot_path(version)} "
                    f"({snap['n_features']} фич, hash={snap['hash'][:12]}…)"
                )
            )
        else:
            try:
                assert_feature_freeze(version=version, autocreate=False)
                self.stdout.write(
                    self.style.SUCCESS(
                        f"Snapshot уже существует и совпадает ({existing['n_features']} фич). "
                        "Используйте --force для пересоздания."
                    )
                )
            except FeatureFreezeError as exc:
                self.stderr.write(self.style.ERROR(str(exc)))
                raise SystemExit(3) from exc
