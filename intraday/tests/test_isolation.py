"""Regression tests for the paper process' import boundary and public wire protocol."""

import ast
import io
import json
import os
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlsplit

from intraday import feed

LOCAL_IMPORTS = {"archive", "broker", "feed", "report", "runtime", "strategy"}
OFFLINE_IMPORTS = {
    "__future__",
    "argparse",
    "collections",
    "contextlib",
    "copy",
    "dataclasses",
    "datetime",
    "decimal",
    "fcntl",
    "hashlib",
    "itertools",
    "json",
    "math",
    "msvcrt",
    "os",
    "pathlib",
    "signal",
    "sqlite3",
    "statistics",
    "sys",
    "time",
    "zlib",
}
FEED_IMPORTS = {
    "concurrent.futures",
    "http.client",
    "threading",
    "urllib.parse",
    "urllib.request",
    "websockets.exceptions",
    "websockets.sync.client",
}
SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
PUBLIC_TOPICS = {
    f"{prefix}.{symbol}"
    for symbol in SYMBOLS
    for prefix in ("publicTrade", "allLiquidation", "tickers", "orderbook.50")
}


class IsolationTests(unittest.TestCase):
    def test_no_private_clients_dynamic_execution_or_credential_access_in_paper_package(self):
        package = Path(feed.__file__).parent
        files = [p for p in package.rglob("*.py") if "tests" not in p.relative_to(package).parts]
        self.assertTrue(files)
        for file in files:
            tree = ast.parse(file.read_text(encoding="utf-8"))
            parents = {
                child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)
            }
            allowed = OFFLINE_IMPORTS | (FEED_IMPORTS if file.name == "feed.py" else set())
            for node in ast.walk(tree):
                location = f"{file.name}:{getattr(node, 'lineno', 0)}"
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertIn(alias.name, allowed, location)
                if isinstance(node, ast.ImportFrom):
                    if node.level:
                        self.assertEqual(node.level, 1, location)
                        self.assertIn(node.module, LOCAL_IMPORTS, location)
                    else:
                        self.assertIn(node.module, allowed, location)
                    for alias in node.names:
                        self.assertNotIn(alias.name, {"environ", "getenv", "*"}, location)
                if isinstance(node, ast.Attribute):
                    self.assertNotIn(
                        node.attr,
                        {
                            "environ",
                            "environb",
                            "getenv",
                            "getenvb",
                            "load_extension",
                            "system",
                            "popen",
                        },
                        location,
                    )
                if isinstance(node, ast.Name):
                    self.assertNotIn(
                        node.id, {"eval", "exec", "compile", "globals", "getattr"}, location
                    )
                    if node.id == "__import__":
                        # The writer lock uses __import__("os").name solely for platform choice.
                        call = parents[node]
                        self.assertIsInstance(call, ast.Call, location)
                        self.assertEqual(
                            ast.unparse(parents[call]), "__import__('os').name", location
                        )
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    value = node.value.lower()
                    for private in (
                        "bybit_api_key",
                        "bybit_api_secret",
                        "x-bapi-",
                        "/v5/order",
                        "/v5/position",
                        "/v5/account",
                        "/v5/private",
                        "/v5/trade",
                    ):
                        self.assertNotIn(private, value, location)

    def test_all_allowed_http_resources_are_unsigned_public_gets(self):
        resources = ("instruments-info", "funding/history", "mark-price-kline")
        for resource in resources:
            payload = b'{"retCode":0,"result":{"category":"linear","list":[]},"time":1234}'
            with (
                self.subTest(resource=resource),
                patch.dict(
                    os.environ, {"BYBIT_API_KEY": "test-only", "BYBIT_API_SECRET": "unused"}
                ),
                patch.object(feed, "urlopen", return_value=io.BytesIO(payload)) as request,
            ):
                self.assertEqual(feed.market_get(resource, "BTCUSDT"), ([], 1234))
                args, kwargs = request.call_args
                self.assertEqual(len(args), 1)
                self.assertIsInstance(args[0], str)  # no Request, body or authentication headers
                self.assertEqual(set(kwargs), {"timeout"})
                url = urlsplit(args[0])
                self.assertEqual((url.scheme, url.netloc), ("https", "api.bybit.com"))
                self.assertEqual(url.path, "/v5/market/" + resource)
                self.assertEqual(
                    parse_qs(url.query), {"category": ["linear"], "symbol": ["BTCUSDT"]}
                )

    def test_complete_socket_conversation_sends_only_public_subscribe_and_heartbeat(self):
        # Deliver data from all three required activity channels through several
        # simulated heartbeat intervals without opening a network connection.
        topics = [f"{p}.{s}" for s in SYMBOLS for p in ("publicTrade", "tickers", "orderbook.50")]
        messages = [{"op": "subscribe", "req_id": "paper-market", "success": True}]
        for i in range(145):
            topic = topics[i % len(topics)]
            prefix, symbol = topic.rsplit(".", 1)
            if prefix == "tickers":
                data = {
                    "symbol": symbol,
                    "markPrice": "100",
                    "nextFundingTime": "60000",
                    "fundingRate": "0",
                }
            elif prefix == "publicTrade":
                data = [{"s": symbol, "S": "Sell", "p": "100", "v": "2", "T": i, "i": str(i)}]
            else:
                data = {
                    "s": symbol,
                    "u": i + 1,
                    "seq": i + 1,
                    "b": [["99", "2"]],
                    "a": [["101", "2"]],
                }
            messages.append({"topic": topic, "ts": i, "type": "snapshot", "data": data})
        connection = MagicMock()
        ws = connection.__enter__.return_value
        index = 0

        def recv(timeout):
            nonlocal index
            message = messages[index]
            index += 1
            return json.dumps(message)

        ws.recv.side_effect = recv
        with (
            patch.dict(os.environ, {"BYBIT_API_KEY": "test-only", "BYBIT_API_SECRET": "unused"}),
            patch.object(feed, "connect", return_value=connection) as connect,
            patch.object(feed, "PublicRest") as rest,
            patch.object(feed.time, "monotonic", side_effect=lambda: index / 4),
        ):
            rest.return_value.poll.return_value = []
            rows = list(feed.stream(lambda: index >= len(messages)))
        self.assertTrue(any(r["kind"] == "book" for r in rows))
        self.assertTrue(any(r["kind"] == "trade" for r in rows))
        self.assertTrue(any(r["kind"] == "ticker" for r in rows))
        connect.assert_called_once()
        self.assertEqual(connect.call_args.args, ("wss://stream.bybit.com/v5/public/linear",))
        self.assertEqual(
            set(connect.call_args.kwargs), {"open_timeout", "close_timeout", "max_queue"}
        )
        sent = [json.loads(call.args[0]) for call in ws.send.call_args_list]
        first = sent.pop(0)
        self.assertEqual(set(first), {"op", "args", "req_id"})
        self.assertEqual((first["op"], first["req_id"]), ("subscribe", "paper-market"))
        self.assertCountEqual(first["args"], PUBLIC_TOPICS)
        self.assertGreaterEqual(len(sent), 2)
        self.assertTrue(all(frame == {"op": "ping"} for frame in sent))
        rest.return_value.close.assert_called_once()
