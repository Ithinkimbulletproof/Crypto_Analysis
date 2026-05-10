"""
Phase 2.3 — guard test against returning funding-farming logic.

При Bybit VIP 0 любая попытка собирать funding payment заведомо
отрицательна (round-trip 0.075%+ vs typical funding 0.01-0.03%).
См. блок «Decision: collect/farming-режим УДАЛЁН навсегда» в плане.

Этот тест защищает кодовую базу:
  1. Ни одна функция / класс / переменная в `trading/*.py`,
     `live_monitor.py`, `make_predictions.py` НЕ должна называться
     с префиксом capture_funding / farm_funding / collect_funding.
  2. `FUNDING_FARMING_ENABLED` в strategy_config — всегда False.
  3. `FUNDING_FARMING_MIN_VIP_TIER` ≥ 3 (явный bar для разблокировки).

Если когда-нибудь VIP 3+ или native maker rebate — менять только
руками и осознанно (запись в git blame и отдельный PR).
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

BASE_DIR = Path(__file__).resolve().parent.parent

# Папки/файлы, которые проверяем (production trading code).
SCAN_TARGETS = [
    BASE_DIR / "crypto_analysis" / "trading",
    BASE_DIR / "crypto_analysis" / "management" / "commands" / "live_monitor.py",
    BASE_DIR / "crypto_analysis" / "management" / "commands" / "make_predictions.py",
    BASE_DIR / "crypto_analysis" / "ml_models",
]

# Banned identifier patterns (match как идентификатор / def / class / var).
BANNED_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(def|class)\s+(capture_funding|farm_funding|collect_funding)\w*"),
    re.compile(r"\b(capture_funding|farm_funding|collect_funding)\w*\s*="),
    re.compile(r"\b(funding_capture|funding_farm)\w*"),
]

# Допускаются ТОЛЬКО упоминания в комментариях/строках с явным контекстом
# "запрещено" / "ЗАПРЕЩЕНО" / "❌" / "banned" — это документация запрета.
ALLOW_CONTEXT_TOKENS = (
    "запрещ",  # запрещено / запрещены
    "запрет",  # запрет
    "banned",
    "forbidden",
    "❌",
    "не должна",
    "not allowed",
    "lockout",
    "removed",
    "удалён",
    "удалено",
)


def _iter_py_files() -> list[Path]:
    files: list[Path] = []
    for target in SCAN_TARGETS:
        if target.is_file() and target.suffix == ".py":
            files.append(target)
        elif target.is_dir():
            files.extend(target.rglob("*.py"))
    return [f for f in files if "test_" not in f.name]


def _line_has_allow_context(line: str) -> bool:
    lower = line.lower()
    return any(tok in lower for tok in ALLOW_CONTEXT_TOKENS)


# ───────────────────────────────────────────────────────────────
# Source-grep guard
# ───────────────────────────────────────────────────────────────

class TestNoFundingFarmingInSource:
    def test_no_banned_identifiers(self):
        """
        Ни одна функция/класс/переменная в production-коде не должна
        называться capture_funding / farm_funding / collect_funding.
        Контекст-исключение: строки, явно документирующие запрет
        (комментарии с "запрещено", "❌", "banned", "removed", etc).
        """
        offenders: list[tuple[Path, int, str]] = []
        for f in _iter_py_files():
            try:
                lines = f.read_text(encoding="utf-8").splitlines()
            except UnicodeDecodeError:
                continue
            for lineno, line in enumerate(lines, start=1):
                for pat in BANNED_PATTERNS:
                    if pat.search(line) and not _line_has_allow_context(line):
                        offenders.append((f, lineno, line.rstrip()))

        assert not offenders, (
            "Banned funding-farming identifiers found in production code. "
            "VIP 0 → any capture/farm/collect funding logic is "
            "deterministically negative. Remove or wrap in lockout. "
            "Offenders:\n"
            + "\n".join(
                f"  {p}:{lineno}: {line}"
                for p, lineno, line in offenders
            )
        )

    def test_scan_actually_finds_files(self):
        """Sanity: нашли хотя бы один Python-файл в scan targets."""
        files = _iter_py_files()
        assert len(files) > 5, (
            f"Expected several .py files under {SCAN_TARGETS}, got {len(files)}"
        )


# ───────────────────────────────────────────────────────────────
# Config flags
# ───────────────────────────────────────────────────────────────

class TestFundingFarmingConfigFlags:
    def test_farming_disabled(self):
        from crypto_analysis.trading.strategy_config import (
            FUNDING_FARMING_ENABLED,
        )
        assert FUNDING_FARMING_ENABLED is False, (
            "FUNDING_FARMING_ENABLED must remain False until VIP 3+ "
            "or native maker rebate. See Phase 2.3 in the plan."
        )

    def test_min_vip_tier_locked(self):
        from crypto_analysis.trading.strategy_config import (
            FUNDING_FARMING_MIN_VIP_TIER,
        )
        assert FUNDING_FARMING_MIN_VIP_TIER >= 3, (
            "Minimum VIP tier for funding farming must be >= 3 "
            "(round-trip fee ~0.06% required). See Phase 2.3."
        )

    def test_avoidance_window_sane(self):
        from crypto_analysis.trading.strategy_config import (
            FUNDING_AVOIDANCE_WINDOW_MIN,
            FUNDING_AVOIDANCE_RESUME_DELAY_MIN,
        )
        assert 0 < FUNDING_AVOIDANCE_WINDOW_MIN <= 60
        assert 0 <= FUNDING_AVOIDANCE_RESUME_DELAY_MIN <= 30

    def test_carry_boost_disabled(self):
        """VIP 0-safe: contrarian-side boost в funding_confidence_modifier
        выключен по умолчанию. Включение только при VIP 3+ / rebate."""
        from crypto_analysis.trading.strategy_config import (
            FUNDING_CARRY_BOOST_ENABLED,
        )
        assert FUNDING_CARRY_BOOST_ENABLED is False, (
            "FUNDING_CARRY_BOOST_ENABLED must remain False at VIP 0. "
            "Round-trip 0.075% > funding 0.01-0.03% → boost = hidden farming."
        )


# ───────────────────────────────────────────────────────────────
# Self-check: guard would fail if farming logic returned
# ───────────────────────────────────────────────────────────────

class TestGuardCatchesViolations:
    def test_pattern_matches_def_capture_funding(self):
        line = "def capture_funding_payment(self, side):"
        assert any(p.search(line) for p in BANNED_PATTERNS)
        assert not _line_has_allow_context(line)

    def test_pattern_matches_assignment(self):
        line = "collect_funding_mode = True"
        assert any(p.search(line) for p in BANNED_PATTERNS)
        assert not _line_has_allow_context(line)

    def test_documentation_comment_is_not_a_violation(self):
        """Простой текст в комментарии не должен матчиться banned-паттернами
        (они нацелены на def/class/assignment), а если бы матчился —
        ALLOW_CONTEXT_TOKENS его исключают."""
        line = "# capture_funding запрещено при VIP 0"
        matched = any(p.search(line) for p in BANNED_PATTERNS)
        assert (not matched) or _line_has_allow_context(line)

    def test_lockout_doc_in_actual_files_not_flagged(self):
        """Проверка на живом коде: в strategy_config / funding_timer есть
        документация запрета — тест test_no_banned_identifiers должен
        быть зелёным (косвенно через _iter_py_files выше)."""
        from crypto_analysis.trading.strategy_config import (
            FUNDING_FARMING_ENABLED,
        )
        assert FUNDING_FARMING_ENABLED is False
