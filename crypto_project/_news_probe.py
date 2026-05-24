"""Quick check всех RSS источников: latency, кол-во entries, age последней."""
import sys, time
from datetime import datetime, timezone, timedelta

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import os, django
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "crypto_project.settings")
django.setup()

from crypto_analysis.fetching.news_collector import RSS_SOURCES, fetch_rss_headlines

print(f"{'Source':<14} {'Entries':>7} {'Latency':>8} {'Latest age':>14} {'Status'}")
print("-" * 70)
for name, url in RSS_SOURCES.items():
    t0 = time.time()
    items = fetch_rss_headlines(name, url)
    el = time.time() - t0
    if items:
        latest = max(i["published_at"] for i in items)
        age_min = (datetime.now(timezone.utc) - latest).total_seconds() / 60
        age = f"{age_min:>6.0f} min" if age_min < 24*60 else f"{age_min/60:>5.1f} h"
        status = "OK" if age_min < 24*60 else "STALE_FEED"
    else:
        age = "-"
        status = "EMPTY"
    print(f"{name:<14} {len(items):>7d} {el:>6.1f}s   {age:>14}   {status}")

print()
print("Текущий час по UTC:", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"))