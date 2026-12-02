"""Read-only research report over committed events, quality counters and fills."""

import json
import math
from collections import Counter, defaultdict
from datetime import UTC, datetime
from statistics import fmean

from .archive import SYMBOLS, WINDOW_MS


def utc(ms):
    return datetime.fromtimestamp(ms / 1000, UTC).isoformat(timespec="seconds") if ms else None


def trade_metrics(trades):
    """Each completed entry has equal weight. Cluster covariance by UTC day of entry."""
    values = [t["net"] * 10000 / t["notional"] for t in trades]
    mean = fmean(values) if values else None
    clusters = Counter()
    for trade, value in zip(trades, values, strict=True):
        clusters[trade["entry_ts"] // 86400000] += value - mean
    days = len(clusters)
    se = None
    if days >= 2:
        se = math.sqrt(days / (days - 1) * sum(x * x for x in clusters.values())) / len(values)
    return mean, days, se


def make_report(db, asof):
    db.execute("BEGIN")
    try:
        return _report(db, asof)
    finally:
        db.rollback()


def _report(db, asof):
    settings = dict(db.execute("SELECT key,value FROM settings"))
    state = json.loads(settings.get("broker", "{}"))
    start = int(settings.get("start", "0"))
    end = start + WINDOW_MS if start else None
    closed = {}
    diagnostics = defaultdict(list)
    reasons = {}
    classified = Counter()
    for kind, symbol, reason, n in db.execute(
        "SELECT kind,symbol,reason,count(*) FROM journal GROUP BY kind,symbol,reason"
    ):
        reasons[f"{symbol} {kind} {reason}"] = n
        if (kind, reason) in {("signal", "continuation"), ("skip", "fading")}:
            classified[reason] += n
    for (body,) in db.execute(
        """SELECT body FROM journal WHERE kind IN ('exit','funding_adjustment','outcome') ORDER BY id"""
    ):
        row = json.loads(body)
        if row["kind"] == "exit":
            closed[row["trade_id"]] = row
        elif row["kind"] == "funding_adjustment":
            trade = closed.get(row["trade_id"])
            if trade is not None:
                trade.update(
                    funding=row["funding_total"],
                    net=row["net"],
                    funding_pending=row["funding_pending"],
                )
        elif row["reason"] == "forward_mid_10m":
            diagnostics[row["classification"]].append(row["forward_bps"])
    trades = list(closed.values())
    mean, days, se = trade_metrics(trades)
    open_positions = list(state.get("positions", {}))
    pending = list(state.get("pending", {}))
    obligations = len(state.get("obligations", {}))
    uncertain = sum(bool(t.get("funding_pending")) for t in trades)
    total_minutes = len(SYMBOLS) * (WINDOW_MS // 60000)
    covered = db.execute("SELECT count(*) FROM coverage WHERE mask=7").fetchone()[0]
    elapsed_minutes = min(WINDOW_MS // 60000, max(0, (asof - start) // 60000 + 1)) if start else 0
    counts = {
        f"{symbol} {kind}": {"events": n, "late_over_2s": stale, "future": future}
        for symbol, kind, n, stale, future in db.execute(
            "SELECT * FROM counts ORDER BY symbol,kind"
        )
    }
    evidence = {
        "closed_trades_200": len(trades) >= 200,
        "active_entry_days_30": days >= 30,
        "coverage_95pct": covered >= total_minutes * 0.95,
        "flat_and_settled": not (open_positions or pending or obligations or uncertain),
    }
    verdict = "Идёт сбор. Недостаточно наблюдений для итогового вывода."
    if not start:
        verdict = "Ожидание первого свежего стакана."
    elif asof >= end:
        if not all(evidence.values()):
            verdict = "Окно закрыто. Недостаточно данных для оценки."
        elif se is not None and mean >= 5 and mean - 1.96 * se > 0 and mean > 2.1585 * se:
            verdict = "Бумажный эксперимент прошёл зарегистрированные пороги."
        else:
            verdict = "Окно закрыто. Гипотеза не прошла зарегистрированные пороги."
    first = db.execute("SELECT first_recv FROM tape ORDER BY id LIMIT 1").fetchone()
    last = db.execute("SELECT last_recv FROM tape ORDER BY id DESC LIMIT 1").fetchone()
    return {
        "mode": "paper",
        "protocol_sha256": settings["signature"],
        "verdict": verdict,
        "first_book_utc": utc(start),
        "entry_cutoff_utc": utc(end),
        "report_utc": utc(asof),
        "first_record_utc": utc(first[0]) if first else None,
        "last_record_utc": utc(last[0]) if last else None,
        "events": sum(item["events"] for item in counts.values()),
        "channels": counts,
        "covered_symbol_minutes": covered,
        "elapsed_symbol_minutes": elapsed_minutes * len(SYMBOLS),
        "target_symbol_minutes": total_minutes,
        "reasons": reasons,
        "closed_trades": len(trades),
        "entry_days": days,
        "open_positions": open_positions,
        "pending": pending,
        "funding_obligations": obligations,
        "trades_with_pending_funding": uncertain,
        "trades_across_gaps": sum(bool(t.get("data_gap")) for t in trades),
        "cash_usdt": state.get("cash"),
        "costs_usdt": {
            key: sum(t[key] for t in trades)
            for key in ("gross", "spread", "slippage", "fee", "funding", "net")
        },
        "mean_net_bps": mean,
        "cluster_se_bps": se if end and asof >= end else None,
        "lower_95_bps": mean - 1.96 * se if end and asof >= end and se is not None else None,
        "forward_mid_10m": {
            label: {
                "classified": n,
                "n": len(diagnostics[label]),
                "mean_bps": fmean(diagnostics[label]) if diagnostics[label] else None,
                "unavailable_or_pending": n - len(diagnostics[label]),
            }
            for label, n in classified.items()
        },
        "criteria": evidence,
    }


def render(report):
    costs = report["costs_usdt"]
    lines = [
        f"Бумажная торговля · {report['report_utc']}",
        report["verdict"],
        f"Первый свежий стакан UTC: {report['first_book_utc'] or '—'}",
        f"Конец окна входов UTC: {report['entry_cutoff_utc'] or '—'}",
        f"Записано событий: {report['events']}. Последняя запись UTC: {report['last_record_utc'] or '—'}",
        f"Закрытые сделки: {report['closed_trades']} / 200. Дни входа: {report['entry_days']} / 30.",
        f"Полные символо-минуты: {report['covered_symbol_minutes']} из {report['elapsed_symbol_minutes']} "
        f"прошедших и начатых; цель ≥95% от {report['target_symbol_minutes']}.",
        f"Позиции: {report['open_positions']}. Ожидающие решения: {report['pending']}. "
        f"Неподтверждённый funding: {report['funding_obligations']}.",
        "Закрытые сделки, USDT: " + ", ".join(f"{k}={v:.6f}" for k, v in costs.items()),
        f"Среднее net, б.п.: {report['mean_net_bps']}. Нижняя граница 95%: {report['lower_95_bps']}.",
        "Каналы (число событий / задержка >2 с / часы биржи впереди ПК):",
    ]
    for key, value in report["channels"].items():
        lines.append(f"  {key}: {value['events']} / {value['late_over_2s']} / {value['future']}")
    lines.append("Причины решений и состояние потока:")
    lines.extend(f"  {key}: {n}" for key, n in report["reasons"].items())
    if report["forward_mid_10m"]:
        lines.append(f"Движение mid через 10 минут по классам: {report['forward_mid_10m']}")
    return "\n".join(lines)
