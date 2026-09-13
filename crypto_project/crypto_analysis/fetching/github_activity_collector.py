"""
GitHub dev-activity collector (Фаза 2.1e).

Для каждой монеты есть главный репозиторий. GitHub public API (REST v3)
позволяет бесплатно получить:

    /repos/{owner}/{repo}/stats/commit_activity
        → weekly commits за последние 52 недели (массив из 52 точек)
    /repos/{owner}/{repo}/stats/contributors
        → всех контрибьюторов и их commits по неделям
    /repos/{owner}/{repo}
        → stargazers_count, forks_count, open_issues_count, updated_at

Лимиты:
    — без токена: 60 req/hour
    — с токеном (free): 5000 req/hour

Токен читается из env var GITHUB_TOKEN (optional). При его наличии мы
можем без стресса тянуть все 21 репо раз в 6 часов.

Что пишем в OnchainData:
    symbol='<BASE>' (BTC/ETH/…), source='github',
      metric_name='dev_commits_1w'            → коммитов за последнюю неделю
      metric_name='dev_commits_4w'            → коммитов за 4 недели
      metric_name='dev_commits_12w'           → коммитов за 12 недель
      metric_name='dev_commits_52w_total'     → total за 52 недели
      metric_name='dev_contributors_active_4w'→ уникальных активных контриб-ов
      metric_name='dev_stars'                 → stargazers
      metric_name='dev_forks'                 → forks
      metric_name='dev_open_issues'           → open issues

Weekly timeseries для дальнейшего Z-score/streak считаем derived в feature
engineering — хранить всю понедельную историю в БД не нужно: снимка
за 1/4/12/52 недели достаточно для всех стандартных фич.

Historical backfill возможен (у GitHub stats/commit_activity — 52 недели).
Для coinmetrics-паттерна: при каждом вызове пишем СНИМОК, плюс 52-недельную
weekly-серию с timestamp=начало_недели — пусть feature engineer решит.
"""

from __future__ import annotations

import contextlib
import logging
import os
import time
from datetime import UTC, datetime

from crypto_analysis.fetching._db import save_onchain_objs
from crypto_analysis.fetching._http import RETRY, build_session, get_json
from crypto_analysis.fetching.coin_registry import GITHUB_REPO_BY_BASE

logger = logging.getLogger("github_activity_collector")

GH_BASE = "https://api.github.com"
REQUEST_TIMEOUT = 45
REQUEST_PAUSE = 1.5
SOURCE = "github"
STATS_COMPILING_PAUSE_SEC = 5  # GitHub отдаёт 202, пока считает stats

_SESSION = build_session(headers={})

# symbol → (owner, repo): единый справочник монет (coin_registry).
COIN_REPOS: dict[str, tuple[str, str]] = GITHUB_REPO_BY_BASE


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


def _headers() -> dict[str, str]:
    token = os.environ.get("GITHUB_TOKEN")
    h = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "CryptoAnalysis/1.0 (dev-activity)",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


def _on_stats_compiling(resp):
    """202 Accepted: GitHub считает stats — подождать и повторить."""
    logger.info(
        "GitHub 202 (stats compiling) on %s, retry in %ds",
        resp.url,
        STATS_COMPILING_PAUSE_SEC,
    )
    time.sleep(STATS_COMPILING_PAUSE_SEC)
    return RETRY


def _on_forbidden(resp):
    """403: rate limit или abuse detection — ретраить бессмысленно."""
    logger.warning(
        "GitHub 403 on %s (remaining=%s, reset=%s)",
        resp.url,
        resp.headers.get("X-RateLimit-Remaining"),
        resp.headers.get("X-RateLimit-Reset"),
    )


def _on_not_found(resp):
    logger.warning("GitHub 404 on %s (repo moved/deleted?)", resp.url)


def _get_json(url: str, max_retries: int = 3):
    """GET к GitHub API с учётом его особых статусов (202/403/404)."""
    return get_json(
        url,
        session=_SESSION,
        headers=_headers(),
        timeout=REQUEST_TIMEOUT,
        max_retries=max_retries,
        label="GitHub",
        log=logger,
        status_handlers={
            202: _on_stats_compiling,
            403: _on_forbidden,
            404: _on_not_found,
        },
    )


# ---------------------------------------------------------------------------
# Core
# ---------------------------------------------------------------------------


def _save_objs(objs: list) -> int:
    return save_onchain_objs(objs, log=logger, label="github")


def fetch_repo_activity(symbol: str, owner: str, repo: str) -> list:
    """
    Забирает для одного репозитория:
      - stats/commit_activity (52 weekly)
      - repo meta (stars/forks/open_issues)
    И возвращает список OnchainData-объектов.
    """
    from crypto_analysis.models import OnchainData

    objs: list = []
    now = datetime.now(UTC).replace(second=0, microsecond=0)

    # 1) commit activity
    ca = _get_json(f"{GH_BASE}/repos/{owner}/{repo}/stats/commit_activity")
    time.sleep(REQUEST_PAUSE)
    if isinstance(ca, list) and ca:
        # ca — массив из ~52 элементов, каждый {"week": unix_ts, "total": N, "days":[..7..]}
        commits_by_week = [
            (int(w.get("week", 0)), int(w.get("total", 0))) for w in ca if isinstance(w, dict)
        ]
        commits_by_week.sort(key=lambda x: x[0])

        # Weekly timeseries (52 weeks) — каждую неделю пишем как отдельную запись
        for ts_sec, total in commits_by_week:
            if ts_sec <= 0:
                continue
            week_start = datetime.fromtimestamp(ts_sec, tz=UTC).replace(
                hour=0,
                minute=0,
                second=0,
                microsecond=0,
            )
            objs.append(
                OnchainData(
                    symbol=symbol,
                    timestamp=week_start,
                    source=SOURCE,
                    metric_name="dev_commits_weekly",
                    value=float(total),
                )
            )

        # Rolled-up метрики (снимок на now):
        last_weeks = [t for _, t in commits_by_week[-1:]]
        last_4w = [t for _, t in commits_by_week[-4:]]
        last_12w = [t for _, t in commits_by_week[-12:]]

        def _row(metric: str, value: float):
            objs.append(
                OnchainData(
                    symbol=symbol,
                    timestamp=now,
                    source=SOURCE,
                    metric_name=metric,
                    value=float(value),
                )
            )

        _row("dev_commits_1w", sum(last_weeks))
        _row("dev_commits_4w", sum(last_4w))
        _row("dev_commits_12w", sum(last_12w))
        _row("dev_commits_52w_total", sum(t for _, t in commits_by_week))

    # 2) contributors (активных за последние 4 недели)
    contrib = _get_json(f"{GH_BASE}/repos/{owner}/{repo}/stats/contributors")
    time.sleep(REQUEST_PAUSE)
    if isinstance(contrib, list) and contrib:
        active_4w = 0
        for c in contrib:
            if not isinstance(c, dict):
                continue
            weeks = c.get("weeks") or []
            # Проверим последние 4 недели
            recent = weeks[-4:] if len(weeks) >= 4 else weeks
            if any(int(w.get("c", 0)) > 0 for w in recent if isinstance(w, dict)):
                active_4w += 1
        objs.append(
            OnchainData(
                symbol=symbol,
                timestamp=now,
                source=SOURCE,
                metric_name="dev_contributors_active_4w",
                value=float(active_4w),
            )
        )

    # 3) repo meta
    meta = _get_json(f"{GH_BASE}/repos/{owner}/{repo}")
    time.sleep(REQUEST_PAUSE)
    if isinstance(meta, dict):
        for metric, key in [
            ("dev_stars", "stargazers_count"),
            ("dev_forks", "forks_count"),
            ("dev_open_issues", "open_issues_count"),
            ("dev_watchers", "subscribers_count"),
        ]:
            v = meta.get(key)
            if v is None:
                continue
            with contextlib.suppress(TypeError, ValueError):
                objs.append(
                    OnchainData(
                        symbol=symbol,
                        timestamp=now,
                        source=SOURCE,
                        metric_name=metric,
                        value=float(v),
                    )
                )

    return objs


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def collect_all_coins(coins: dict[str, tuple[str, str]] | None = None) -> int:
    """Один полный цикл по всем монетам."""
    coins = coins or COIN_REPOS
    total = 0
    for sym, (owner, repo) in coins.items():
        try:
            objs = fetch_repo_activity(sym, owner, repo)
            if objs:
                total += _save_objs(objs)
        except Exception:
            logger.exception("GitHub fetch failed for %s (%s/%s)", sym, owner, repo)
    logger.info("GitHub activity cycle: wrote %d rows across %d coins", total, len(coins))
    return total
