"""
Fetch BTC/USDT OHLCV data from Binance and save as CSV files compatible with Kronos.

Usage:
    pip install ccxt
    python fetch_btc_data.py

Outputs (in btc/data/):
    btc_1h.csv   - 1-hour candles (~2 years)
    btc_4h.csv   - 4-hour candles (~2 years)
    btc_1d.csv   - 1-day candles  (~5 years)
"""

import os
import time
import pandas as pd

try:
    import ccxt
except ImportError:
    raise SystemExit("Install ccxt first:  pip install ccxt")

TIMEFRAMES = {
    "1h":  {"limit_per_call": 1000, "total_candles": 17520},  # ~2 years
    "4h":  {"limit_per_call": 1000, "total_candles": 4380},   # ~2 years
    "1d":  {"limit_per_call": 1000, "total_candles": 1825},   # ~5 years
}

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "data")


def fetch_ohlcv(exchange, symbol: str, timeframe: str, total_candles: int, limit: int = 1000) -> pd.DataFrame:
    all_candles = []
    since = None

    while len(all_candles) < total_candles:
        candles = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=limit)
        if not candles:
            break
        all_candles.extend(candles)
        since = candles[-1][0] + 1
        time.sleep(exchange.rateLimit / 1000)
        if len(candles) < limit:
            break

    df = pd.DataFrame(all_candles, columns=["timestamps", "open", "high", "low", "close", "volume"])
    df["timestamps"] = pd.to_datetime(df["timestamps"], unit="ms", utc=True)
    df["timestamps"] = df["timestamps"].dt.tz_localize(None)
    df["amount"] = df["close"] * df["volume"]
    df = df.drop_duplicates("timestamps").sort_values("timestamps").reset_index(drop=True)
    return df.tail(total_candles).reset_index(drop=True)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    exchange = ccxt.binance({"enableRateLimit": True})
    symbol = "BTC/USDT"

    for tf, cfg in TIMEFRAMES.items():
        print(f"Fetching {symbol} {tf} candles...")
        df = fetch_ohlcv(exchange, symbol, tf, cfg["total_candles"], cfg["limit_per_call"])
        out_path = os.path.join(OUTPUT_DIR, f"btc_{tf}.csv")
        df.to_csv(out_path, index=False)
        print(f"  Saved {len(df)} rows → {out_path}")

    print("\nDone. Files saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
