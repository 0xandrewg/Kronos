"""
Generate synthetic BTC/USDT OHLCV data using Geometric Brownian Motion.

Produces data statistically similar to real BTC — same volatility regime,
realistic OHLC relationships, and volume patterns — for local testing without
internet access. Replace with fetch_btc_data.py output for real predictions.

Usage:
    python generate_synthetic_btc.py
"""

import os
import numpy as np
import pandas as pd

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "data")

# Real BTC approximate parameters (annualized)
BTC_PARAMS = {
    "start_price": 30000.0,
    "annual_drift": 0.60,       # ~60% annual return (optimistic but plausible)
    "annual_vol":   1.20,       # ~120% annualized volatility
}

TIMEFRAMES = {
    "1h":  {"n_bars": 17520, "hours_per_bar": 1},    # ~2 years
    "4h":  {"n_bars": 4380,  "hours_per_bar": 4},    # ~2 years
    "1d":  {"n_bars": 1825,  "hours_per_bar": 24},   # ~5 years
}


def simulate_ohlcv(n_bars: int, hours_per_bar: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    dt = hours_per_bar / 8760          # fraction of a year per bar
    mu  = BTC_PARAMS["annual_drift"]
    sig = BTC_PARAMS["annual_vol"]
    S0  = BTC_PARAMS["start_price"]

    # Log-normal close prices
    log_returns = rng.normal((mu - 0.5 * sig**2) * dt, sig * np.sqrt(dt), n_bars)
    closes = S0 * np.exp(np.cumsum(log_returns))

    # Simulate intra-bar high/low with realistic spread
    bar_range_pct = np.abs(rng.normal(0, sig * np.sqrt(dt), n_bars)) + sig * np.sqrt(dt) * 0.3
    highs  = closes * (1 + bar_range_pct * rng.uniform(0.3, 0.7, n_bars))
    lows   = closes * (1 - bar_range_pct * rng.uniform(0.3, 0.7, n_bars))

    # Open: previous close ± small gap
    opens  = np.empty(n_bars)
    opens[0] = S0
    opens[1:] = closes[:-1] * (1 + rng.normal(0, sig * np.sqrt(dt) * 0.1, n_bars - 1))

    # Clip so open/close is within high/low
    highs = np.maximum(highs, np.maximum(opens, closes))
    lows  = np.minimum(lows,  np.minimum(opens, closes))

    # Volume: log-normal with mean ~$1B/bar scaled to hours
    avg_daily_vol_usd = 20e9       # ~$20B daily BTC volume
    avg_bar_vol_usd   = avg_daily_vol_usd * hours_per_bar / 24
    vol_btc = rng.lognormal(
        mean=np.log(avg_bar_vol_usd / closes),
        sigma=0.5,
        size=n_bars,
    )
    amounts = vol_btc * closes

    start = pd.Timestamp("2022-01-01 00:00:00")
    timestamps = pd.date_range(start, periods=n_bars, freq=f"{hours_per_bar}h")

    return pd.DataFrame({
        "timestamps": timestamps,
        "open":   opens,
        "high":   highs,
        "low":    lows,
        "close":  closes,
        "volume": vol_btc,
        "amount": amounts,
    })


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for tf, cfg in TIMEFRAMES.items():
        df = simulate_ohlcv(cfg["n_bars"], cfg["hours_per_bar"], seed=42)
        out_path = os.path.join(OUTPUT_DIR, f"btc_{tf}.csv")
        df.to_csv(out_path, index=False)
        start_p = df["close"].iloc[0]
        end_p   = df["close"].iloc[-1]
        print(f"[{tf}] {len(df)} bars  ${start_p:,.0f} → ${end_p:,.0f}  → {out_path}")
    print("\nSynthetic data ready. Replace with fetch_btc_data.py output for real predictions.")


if __name__ == "__main__":
    main()
