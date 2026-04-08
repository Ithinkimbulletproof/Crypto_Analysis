@echo off
cd /d "C:\Program Files\PyProjects\Crypto_Analysis\crypto_project"

set "PYTHON=C:\Program Files\PyProjects\Crypto_Analysis\.venv\Scripts\python.exe"

REM --- Data collectors (all background) ---

REM Liquidation collector - Bybit WS
start "" /B "%PYTHON%" manage.py collect_liquidations

REM Liquidation collector - Binance WS (cross-exchange)
start "" /B "%PYTHON%" manage.py collect_binance_liquidations

REM Orderbook microstructure - Bybit WS depth 50, aggregate every 60s
start "" /B "%PYTHON%" manage.py collect_orderbook

REM Extra derivatives - Binance taker buy/sell + estimated liq levels, loop 15 min
start "" /B "%PYTHON%" manage.py collect_extra_derivatives --loop --interval 15

REM Cross-asset macro - BTC.D, DXY, VIX, SPX, Gold, US10Y, loop 30 min
start "" /B "%PYTHON%" manage.py collect_cross_asset --loop --interval 30

REM Sentiment - Fear and Greed + CoinGecko trending, loop 30 min
start "" /B "%PYTHON%" manage.py collect_sentiment --loop --interval 30

REM News headlines - RSS feeds for future FinBERT NLP, loop 15 min
start "" /B "%PYTHON%" manage.py collect_news --loop --interval 15

REM --- Live monitor (foreground - keeps console alive) ---
"%PYTHON%" manage.py live_monitor
