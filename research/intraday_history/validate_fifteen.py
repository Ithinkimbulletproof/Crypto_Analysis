"""Audit native 15m as the last candidate resolution in the registered protocol."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from . import archive as ar
from .archive_repair import disputed_days
from .cross_resolution import BLOCK, OUT, compare
from .validate_five import check_day


def run(final):
    originals = json.loads((ar.BASE / "coverage_1m.json").read_text(encoding="utf8"))
    report, coverage = {}, {}
    for sym in ar.SYMBOLS:
        root = ar.BASE / sym
        source = originals[sym]
        raw_path = OUT / (sym + "_15m.parquet")
        native = pd.read_parquet(raw_path)
        lower, upper = (
            ar.ms(pd.Timestamp(source[k])) for k in ("expected_from", "expected_until_exclusive")
        )
        if not np.array_equal(native.open_ms, np.arange(lower, upper, BLOCK)):
            raise ValueError(f"Incorrect native coverage for {sym}")
        if not ar.valid_bar_rows(native).all():
            raise ValueError(f"Invalid native 15m for {sym}")
        coverage[sym] = {
            **source,
            "bars": len(native),
            "expected_bars": len(native),
            "parquet_sha256": ar.file_sha(raw_path),
            "last_bar": ar.iso(upper - BLOCK),
            "zero_trade_bars": int(native.trades.eq(0).sum()),
            "complete_grid": True,
            "missing_bars": 0,
        }
        minutes = pd.read_parquet(root / "bars.parquet")
        dates = set(disputed_days(sym, minutes.set_index("open_ms")))
        dates.update(
            pd.to_datetime(native.open_ms[native.trades == 0], unit="ms", utc=True).dt.strftime(
                "%Y-%m-%d"
            )
        )
        if final:
            ref = json.loads(
                (ar.BASE / "daily_reference" / "summary.json").read_text(encoding="utf8")
            )[sym]
            if ref["original_parquet_sha256"] != source["parquet_sha256"]:
                raise ValueError("Daily checks did not audit the current original file")
            checked = json.loads((ar.BASE / "validated_1m.json").read_text(encoding="utf8"))[sym]
            if checked.get("daily_check_sha256") != ar.file_sha(
                ar.BASE / "daily_reference" / "summary.json"
            ):
                raise ValueError("Wait for the minute audit against the final daily reference")
            repaired = pd.read_parquet(ar.BASE / checked["parquet_path"])
            if ar.file_sha(ar.BASE / checked["parquet_path"]) != checked["parquet_sha256"]:
                raise ValueError("Unexpected repaired 1m file")
            diffs = compare(repaired, native)
            dates.update(pd.to_datetime(diffs.index, unit="ms", utc=True).strftime("%Y-%m-%d"))
            dates.update(ref["days_with_differences"])
            dates.update(
                x["period"]
                for x in json.loads(
                    (ar.BASE / checked["provenance_path"]).read_text(encoding="utf8")
                )
            )
        bars = native.set_index("open_ms")
        traces = []
        changes = 0
        with ThreadPoolExecutor(3) as pool:
            for patch, day in pool.map(
                partial(check_day, sym, original=bars.copy(deep=False), minutes=15), sorted(dates)
            ):
                traces.append(day)
                for t, row in patch.items():
                    bars.loc[t, list(row)] = list(row.values())
                changes += len(patch)
        path = root / "bars_15m_verified.parquet"
        bars.reset_index().to_parquet(path, compression="zstd", index=False)
        provenance = root / "native_15m_reconciliation.json"
        ar.save_json(provenance, traces)
        unresolved = sum(len(x["unresolved"]) for x in traces)
        report[sym] = {
            "admissible": unresolved == 0,
            "native_only_admissible": unresolved == 0,
            "reason": "native prices and flows verified on flagged dates"
            if not unresolved
            else f"{unresolved} unresolved bars or sources",
            "verified_days": len(dates),
            "native_replacements": changes,
            "unresolved": unresolved,
            "parquet_path": path.relative_to(ar.BASE).as_posix(),
            "parquet_sha256": ar.file_sha(path),
            "provenance_path": provenance.relative_to(ar.BASE).as_posix(),
            "provenance_sha256": ar.file_sha(provenance),
        }
        print(
            sym,
            "15m native:",
            {
                k: report[sym][k]
                for k in ("admissible", "verified_days", "native_replacements", "unresolved")
            },
            flush=True,
        )
    ar.save_json(ar.BASE / "coverage_15m.json", coverage)
    ar.save_json(
        ar.BASE / ("validated_15m.json" if final else "preliminary_validation_15m.json"), report
    )
    if final:
        save_quality_summary()


def save_quality_summary():
    result = {"resolution_minutes": {}, "window_end_exclusive": ar.END.isoformat()}
    for step in (1, 5, 15):
        source = ar.BASE / f"validated_{step}m.json"
        result["resolution_minutes"][str(step)] = json.loads(source.read_text(encoding="utf8"))
    ar.save_json(Path(__file__).with_name("binance_quality.json"), result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true")
    run(parser.parse_args().final)
