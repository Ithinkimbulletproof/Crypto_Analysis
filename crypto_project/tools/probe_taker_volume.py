"""
Probe Binance Taker Buy/Sell Volume endpoint.
"""

import contextlib
import os
import sys
import time

import django

with contextlib.suppress(AttributeError, ValueError, OSError):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "crypto_project.settings")
django.setup()

from crypto_analysis.fetching.derivatives_extra_collector import _binance_request  # noqa: E402

print("Probing Binance Taker Buy/Sell Volume...")
t0 = time.time()
data = _binance_request(
    "/futures/data/takerlongshortRatio", {"symbol": "BTCUSDT", "period": "1h", "limit": 2}
)
el = time.time() - t0

if data:
    print(f"Success in {el:.2f}s! Got {len(data)} records.")
    for r in data:
        print(f"  {r}")
else:
    print(f"Failed after {el:.2f}s. Returned None.")
