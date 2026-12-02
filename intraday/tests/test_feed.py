import json
import unittest
from unittest.mock import MagicMock, patch

from intraday import feed

SYMBOL = "BTCUSDT"


def book(u=10, seq=200, bids=(("100", "2"),), asks=(("101", "3"),), mode="snapshot"):
    return {
        "topic": "orderbook.50.BTCUSDT",
        "ts": 1_001,
        "cts": 1_000,
        "type": mode,
        "data": {"s": SYMBOL, "u": u, "seq": seq, "b": bids, "a": asks},
    }


class FeedTests(unittest.TestCase):
    def setUp(self):
        self.decoder = feed.Decoder()

    def rows(self, frame):
        return list(self.decoder.decode(frame, 1100))

    def test_snapshot_delta_and_cross_sequence(self):
        self.rows(book())
        delta = book(16, 245, (("100", "0"), ("99", "4")), (), "delta")
        (row,) = self.rows(delta)
        self.assertEqual(row["data"]["bids"], [(99, 4)])
        self.assertEqual(row["data"]["asks"], [(101, 3)])
        self.assertEqual((row["ts"], row["data"]["published"], row["recv"]), (1000, 1001, 1100))
        self.assertEqual([], self.rows(delta))
        with self.assertRaisesRegex(feed.FeedError, "sequence_break"):
            self.rows(book(15, 246, (), (), "delta"))

    def test_snapshot_restart_invalidates_warmup_and_discards_old_levels(self):
        self.rows(book())
        gap, row = self.rows(book(1, 3, (("95", "1"),), (("96", "2"),)))
        self.assertEqual(gap["data"]["reason"], "book_resnapshot")
        self.assertEqual(row["data"]["asks"], [(96, 2)])
        self.assertEqual(row["data"]["bids"], [(95, 1)])

    def test_no_delta_before_snapshot_and_reject_crossed_and_bad_levels(self):
        with self.assertRaisesRegex(feed.FeedError, "without_snapshot"):
            self.rows(book(mode="delta"))
        with self.assertRaisesRegex(feed.FeedError, "crossed_book"):
            self.rows(book(bids=(("101", "4"),)))
        with self.assertRaisesRegex(feed.FeedError, "nonfinite"):
            self.rows(book(bids=(("NaN", "2"),)))

    def test_ticker_delta_does_not_erase_funding_and_cannot_seed_first(self):
        frame = {
            "topic": "tickers.BTCUSDT",
            "ts": 1040,
            "type": "delta",
            "data": {"symbol": SYMBOL, "markPrice": "110"},
        }
        with self.assertRaisesRegex(feed.FeedError, "without_snapshot"):
            self.rows(frame)
        self.rows(
            {
                **frame,
                "type": "snapshot",
                "data": {**frame["data"], "nextFundingTime": "60000", "fundingRate": "-0.00001"},
            }
        )
        (row,) = self.rows(frame)
        self.assertEqual(row["data"], {"mark": 110, "next_funding": 60000, "rate": -0.00001})

    def test_taker_and_liquidated_position_have_opposite_signs(self):
        trade = {"T": 900, "s": SYMBOL, "S": "Buy", "p": "100", "v": ".2", "i": "a1", "seq": 3}
        frame = {
            "topic": "publicTrade.BTCUSDT",
            "type": "snapshot",
            "ts": 990,
            "data": [trade, {**trade, "S": "Sell", "i": "a2", "T": 901}, trade],
        }
        rows = self.rows(frame)
        self.assertEqual(
            [(r["ts"], r["recv"], r["data"]["side"]) for r in rows],
            [(900, 1100, 1), (901, 1100, -1)],
        )
        self.assertEqual([], self.rows(frame))
        rows = self.rows({**frame, "topic": "allLiquidation.BTCUSDT", "data": frame["data"][:2]})
        self.assertEqual([r["data"]["side"] for r in rows], [-1, 1])

    def test_pre_ack_snapshot_delivered_only_after_positive_ack(self):
        ack = {"op": "subscribe", "success": True, "req_id": "paper-market"}
        frames = [book(), ack]
        ws = MagicMock()
        ws.recv.side_effect = lambda timeout: json.dumps(frames.pop(0))
        with patch.object(feed, "now_ms", side_effect=[1004, 1050]):
            rows = list(feed.connection(ws, lambda: not frames, None, MagicMock()))
        self.assertEqual([r["kind"] for r in rows], ["health", "book"])
        self.assertEqual((rows[1]["recv"], rows[1]["data"]["wire_recv"]), (1050, 1004))
        self.assertEqual(
            json.loads(ws.send.call_args.args[0]),
            {"op": "subscribe", "args": feed.TOPICS, "req_id": "paper-market"},
        )

    def test_subscription_rejection_and_disconnect_invalidate_all_symbols(self):
        ctx = MagicMock()
        ctx.__enter__.return_value.recv.return_value = json.dumps(
            {"op": "subscribe", "req_id": "paper-market", "success": False}
        )
        for failure in (None, OSError("disconnected")):
            with (
                self.subTest(failure=failure),
                patch.object(feed, "connect", return_value=ctx, side_effect=failure) as connect,
                patch.object(feed, "PublicRest") as rest,
            ):
                rest.return_value.poll.return_value = []
                it = feed.stream(lambda: False)
                row = next(it)
                it.close()
                self.assertEqual((row["kind"], row["symbol"]), ("gap", "*"))
                self.assertEqual(row["data"]["reason"], "connection_reset")
                self.assertEqual(connect.call_args.args, (feed.PUBLIC_SOCKET,))
                rest.return_value.close.assert_called_once()

    def test_missing_book_is_detected_even_if_other_topics_active(self):
        ws = MagicMock()
        with patch.object(feed.time, "monotonic", side_effect=[0, 0, 6]):
            ws.recv.return_value = json.dumps(
                {"op": "subscribe", "req_id": "paper-market", "success": True}
            )
            it = feed.connection(ws, lambda: False, None, MagicMock())
            self.assertEqual(next(it)["kind"], "health")
            with self.assertRaisesRegex(feed.FeedError, "topic_timeout_orderbook"):
                next(it)

    def test_official_settled_rate_mark_minute_open_and_availability(self):
        results = [
            (
                [{"symbol": SYMBOL, "fundingRate": "-0.0002", "fundingRateTimestamp": "60000"}],
                250000,
            ),
            ([["60000", "102", "105", "97", "103"]], 250100),
        ]
        with (
            patch.object(feed, "market_get", side_effect=results) as get,
            patch.object(feed, "now_ms", return_value=251000),
        ):
            row, checked = feed.settlements(SYMBOL, 59000, 119999)
        self.assertEqual(
            [call.args[0] for call in get.call_args_list], ["funding/history", "mark-price-kline"]
        )
        self.assertEqual((row["ts"], row["recv"]), (60000, 251000))
        self.assertEqual(row["data"]["rate"], -0.0002)
        self.assertEqual(row["data"]["mark"], 102)
        self.assertEqual(
            checked["data"], {"reason": "funding_history_checked", "start": 59000, "end": 119999}
        )

    def test_empty_checked_interval_respects_server_publication_grace(self):
        with patch.object(feed, "market_get", return_value=([], 500000)):
            (checked,) = feed.settlements(SYMBOL, 200000, 400000)
        self.assertEqual(checked["data"]["end"], 380000)
        self.assertEqual(checked["data"]["start"], 200000)

    def test_missing_mark_cannot_certify_even_part_of_requested_period(self):
        results = [
            (
                [{"symbol": SYMBOL, "fundingRate": "-0.0002", "fundingRateTimestamp": "60000"}],
                250000,
            ),
            ([], 250100),
        ]
        with (
            patch.object(feed, "market_get", side_effect=results),
            self.assertRaisesRegex(feed.FeedError, "funding_mark_unavailable"),
        ):
            feed.settlements(SYMBOL, 59000, 119999)

    def test_only_public_resources(self):
        with patch.object(feed, "urlopen") as request:
            for path in ("../order/create", "https://example.org/path"):
                with self.assertRaisesRegex(feed.FeedError, "unrecognized_public_resource"):
                    feed.market_get(path, SYMBOL)
            with self.assertRaisesRegex(feed.FeedError, "unrecognized_public_resource"):
                feed.market_get("funding/history", "BTCUSD")
            request.assert_not_called()
