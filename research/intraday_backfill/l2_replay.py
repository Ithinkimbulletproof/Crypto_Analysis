"""Causal top-five replay of archived Bybit L2 messages in local arrival order."""

from bisect import bisect_left, insort

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

COLUMNS = (
    "received_time",
    "event_time",
    "transaction_time",
    "symbol",
    "event_type",
    "final_update_id",
    "prev_final_update_id",
    "last_update_id",
    "side",
    "price",
    "quantity",
)


def _blocks(path, batch_size=131072):
    """Never cut an exchange frame at an Arrow batch boundary."""
    tail = None
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=list(COLUMNS)):
        tab = pa.Table.from_batches([batch])
        if tail is not None:
            tab = pa.concat_tables([tail, tab])
        recv = tab["received_time"].to_numpy()
        updates = tab["final_update_id"].to_numpy()
        last_frame = np.flatnonzero((recv[1:] != recv[:-1]) | (updates[1:] != updates[:-1]))
        if last_frame.size:
            stop = int(last_frame[-1]) + 1
            yield tab.slice(0, stop)
            tail = tab.slice(stop)
        else:
            tail = tab
    if tail is not None:
        yield tail


class _Side:
    def __init__(self):
        self.prices = []  # bids represented as negative prices, best always at index zero
        self.sizes = {}

    def apply(self, p, q):
        if q:
            if p not in self.sizes:
                insort(self.prices, p)
            self.sizes[p] = q
        elif self.sizes.pop(p, None) is not None:
            self.prices.pop(bisect_left(self.prices, p))

    def top(self):
        return [(abs(p), self.sizes[p]) for p in self.prices[:5]]


def book_events(path, symbol, intervals, stats):
    """Yield (arrival_ns, event). Intervals are sorted, disjoint inclusive epoch-ms pairs.

    Unknown books are silent after a gap until a full L2 seed and its next update.
    Emit no retrospective snapshot when a seed is confirmed by subsequent data.
    Stats describe this invocation, including all requested intervals with no rows.
    """
    intervals = list(intervals)
    for i, (start, end) in enumerate(intervals):
        if start > end or (i and start <= intervals[i - 1][1]):
            raise ValueError("L2 intervals must be disjoint, sorted and nonempty")
    stats.update(
        book_frames=0,
        valid_books=0,
        book_gaps=0,
        missing_seed_frames=0,
        covered_seconds=0,
        interval_seconds=len({s for a, b in intervals for s in range(a // 1000, b // 1000 + 1)}),
        missing_seed_intervals=0,
        gap_reasons={},
        initial_snapshots=0,
        noop_updates=0,
        ignored_foreign_snapshots=0,
    )
    if not intervals:
        return
    seen_intervals = set()
    seconds = set()
    pointer = 0
    seeded = tentative = False
    last_u = last_seq = None
    last_recv = 0
    bids, asks = _Side(), _Side()
    notified = False
    # All side/number conversions run once per Arrow block instead of per row.
    for tab in _blocks(path):
        if not pc.all(pc.equal(tab["symbol"], symbol)).as_py():
            raise ValueError(f"Symbol mismatch in {path}")
        recv = tab["received_time"].to_numpy()
        ids = tab["final_update_id"].to_numpy()
        changes = np.flatnonzero((recv[1:] != recv[:-1]) | (ids[1:] != ids[:-1])) + 1
        frame_starts = np.r_[0, changes]
        frame_ends = np.r_[changes, len(recv)].tolist()
        # Read message metadata once per message. Null IDs are not admissible.
        meta = tab.select(COLUMNS[:8]).take(pa.array(frame_starts))
        rtimes = meta["received_time"].to_pylist()
        pub = meta["event_time"].to_pylist()
        cts = meta["transaction_time"].to_pylist()
        types = meta["event_type"].to_pylist()
        us = meta["final_update_id"].to_pylist()
        previous = meta["prev_final_update_id"].to_pylist()
        seqs = meta["last_update_id"].to_pylist()
        if not pc.all(pc.is_in(tab["side"], value_set=pa.array(["bid", "ask", "noop"]))).as_py():
            raise ValueError(f"Unknown book side in {path}")
        sides = pc.equal(tab["side"], "bid").to_pylist()
        prices = pc.cast(tab["price"], pa.float64()).to_numpy()
        amounts = pc.cast(tab["quantity"], pa.float64()).to_numpy()
        noop = pc.equal(tab["side"], "noop").to_numpy()
        valid_noop = noop & (prices == 0) & (amounts == 0)
        noop_frames = np.logical_or.reduceat(noop, frame_starts).tolist()
        malformed = (
            (~np.isfinite(prices)) | (~np.isfinite(amounts)) | (prices <= 0) | (amounts < 0) | noop
        ) & ~valid_noop
        bad_frames = np.logical_or.reduceat(malformed, frame_starts).tolist()
        prices, amounts = prices.tolist(), amounts.tolist()
        frames = zip(
            frame_starts.tolist(),
            frame_ends,
            rtimes,
            pub,
            cts,
            types,
            us,
            previous,
            seqs,
            bad_frames,
            noop_frames,
            strict=True,
        )
        for lo, hi, ns, published, engine_ts, kind, u, prev, seq, bad, has_noop in frames:
            now = ns // 1_000_000
            while pointer < len(intervals) and now > intervals[pointer][1]:
                pointer += 1
            if pointer >= len(intervals):
                stats["missing_seed_intervals"] = len(intervals) - len(seen_intervals)
                return
            selected = now >= intervals[pointer][0]
            snapshot = kind == "snapshot"
            reason = None
            stats["book_frames"] += 1
            if ns < last_recv:
                # Sorting such a file would introduce knowledge unavailable on arrival.
                raise ValueError(f"Reversed receive clock in {path}")
            last_recv = ns
            if (
                bad
                or u is None
                or seq is None
                or published is None
                or (has_noop and (kind != "update" or hi - lo != 1))
            ):
                reason = "invalid_frame"
            elif snapshot:
                checkpoint = ns % 3_600_000_000_000 == 0
                if (engine_ts is None and not checkpoint) or hi - lo > 100:
                    if seeded or tentative:
                        # Older files may interleave snapshots from the independent
                        # REST 1000-level feed. They have no authority over this WS
                        # book. Before emitting anything again, the next WS delta
                        # must continue the unmodified WS sequence.
                        stats["ignored_foreign_snapshots"] += 1
                        continue
                    reason = "ambiguous_snapshot"
                else:
                    bids, asks = _Side(), _Side()
                    if seeded or tentative:
                        reason = "book_resnapshot"
                    seeded, tentative = False, True
                    notified = False
                    stats["initial_snapshots"] += 1
            elif kind != "update":
                reason = "unknown_message_type"
            elif seeded or tentative:
                if u == last_u and seq == last_seq:
                    continue
                if u != last_u + 1 or seq < last_seq or (prev is not None and prev != last_u):
                    # Conservative archival check. A legitimate u jump also suppresses
                    # this book until another full seed; it never produces a fill.
                    reason = "archive_sequence_break"
                elif has_noop:
                    # Genuine empty Bybit delta. Its sequence advances, while
                    # no observable liquidity changed at this timestamp.
                    last_u, last_seq = u, seq
                    stats["noop_updates"] += 1
                    continue
            if reason in (None, "book_resnapshot") and (seeded or tentative):
                for j in range(lo, hi):
                    if sides[j]:
                        bids.apply(-prices[j], amounts[j])
                    else:
                        asks.apply(prices[j], amounts[j])
                if (
                    len(bids.prices) < 5
                    or len(asks.prices) < 5
                    or len(bids.prices) > 50
                    or len(asks.prices) > 50
                    or -bids.prices[0] >= asks.prices[0]
                ):
                    reason = "invalid_depth_or_crossed_book"
                elif not snapshot:
                    seeded, tentative = True, False
                last_u, last_seq = u, seq
            if reason and reason != "book_resnapshot":
                seeded = tentative = False
            if reason:
                stats["gap_reasons"][reason] = stats["gap_reasons"].get(reason, 0) + 1
            if not selected:
                continue
            if not seeded:
                stats["missing_seed_frames"] += 1
                if reason or not notified:
                    why = reason or "await_confirmed_book_seed"
                    yield (
                        ns,
                        {
                            "kind": "gap",
                            "symbol": symbol,
                            "ts": published or now,
                            "recv": now,
                            "data": {"reason": why},
                        },
                    )
                    stats["book_gaps"] += 1
                    notified = True
                continue
            notified = False
            ts = engine_ts if engine_ts is not None else published
            stats["valid_books"] += 1
            if 0 <= now - ts <= 2000:
                seconds.add(now // 1000)
                seen_intervals.add(pointer)
                stats["covered_seconds"] = len(seconds)
            yield (
                ns,
                {
                    "kind": "book",
                    "symbol": symbol,
                    "ts": ts,
                    "recv": now,
                    "data": {
                        "bids": bids.top(),
                        "asks": asks.top(),
                        "u": u,
                        "seq": seq,
                        "snapshot": False,
                        "published": published,
                    },
                },
            )
    stats["missing_seed_intervals"] = len(intervals) - len(seen_intervals)
