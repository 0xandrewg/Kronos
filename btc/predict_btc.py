"""
Zero-shot BTC/USDT price prediction using pretrained Kronos models.

Usage:
    # First fetch data:
    python fetch_btc_data.py

    # Then run predictions:
    python predict_btc.py --timeframe 1h --lookback 400 --pred_len 48
    python predict_btc.py --timeframe 4h --lookback 400 --pred_len 30
    python predict_btc.py --timeframe 1d --lookback 200 --pred_len 14

    # Use a larger model (requires more RAM/VRAM):
    python predict_btc.py --timeframe 1h --model_size base

Options:
    --timeframe   : 1h, 4h, or 1d  (default: 1h)
    --lookback    : historical bars to feed the model (default: 400, max 512)
    --pred_len    : bars to forecast  (default: 48)
    --model_size  : mini | small | base  (default: small)
    --sample_count: prediction samples to average (default: 3)
    --temperature : sampling temperature 0.1-2.0 (default: 1.0)
    --top_p       : nucleus sampling threshold (default: 0.9)
    --no_plot     : skip matplotlib chart
    --save_csv    : save predictions to CSV
    --start_idx   : start index in the dataset (default: uses last window)
"""

import argparse
import os
import sys

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from model import Kronos, KronosTokenizer, KronosPredictor

MODEL_IDS = {
    "mini":  ("NeoQuasar/Kronos-Tokenizer-2k", "NeoQuasar/Kronos-mini",  2048),
    "small": ("NeoQuasar/Kronos-Tokenizer-base", "NeoQuasar/Kronos-small", 512),
    "base":  ("NeoQuasar/Kronos-Tokenizer-base", "NeoQuasar/Kronos-base",  512),
}

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def load_data(timeframe: str) -> pd.DataFrame:
    path = os.path.join(DATA_DIR, f"btc_{timeframe}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Data file not found: {path}\n"
            "Run 'python fetch_btc_data.py' first."
        )
    df = pd.read_csv(path)
    df["timestamps"] = pd.to_datetime(df["timestamps"])
    return df


def plot_prediction(df_hist: pd.DataFrame, pred_df: pd.DataFrame, timeframe: str, pred_len: int):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    fig.suptitle(f"BTC/USDT Kronos Prediction — {timeframe.upper()} candles", fontsize=14, fontweight="bold")

    # Align pred timestamps to the continuation of history
    pred_df = pred_df.copy()
    pred_df.index = df_hist.index[-pred_len:]

    hist_ts = df_hist["timestamps"]
    pred_ts = df_hist["timestamps"].iloc[-pred_len:]

    ax1.plot(hist_ts, df_hist["close"], color="steelblue", linewidth=1.2, label="Historical")
    ax1.plot(pred_ts, pred_df["close"], color="tomato", linewidth=1.5, linestyle="--", label="Forecast")
    ax1.axvline(x=hist_ts.iloc[-pred_len], color="gray", linestyle=":", linewidth=1)
    ax1.set_ylabel("BTC Price (USDT)", fontsize=12)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    ax2.bar(hist_ts, df_hist["volume"], color="steelblue", alpha=0.5, label="Historical", width=0.8)
    ax2.bar(pred_ts, pred_df["volume"], color="tomato", alpha=0.5, label="Forecast", width=0.8)
    ax2.axvline(x=hist_ts.iloc[-pred_len], color="gray", linestyle=":", linewidth=1)
    ax2.set_ylabel("Volume", fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate()

    plt.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="BTC/USDT prediction with Kronos")
    parser.add_argument("--timeframe",    default="1h",    choices=["1h", "4h", "1d"])
    parser.add_argument("--lookback",     type=int, default=400)
    parser.add_argument("--pred_len",     type=int, default=48)
    parser.add_argument("--model_size",   default="small", choices=["mini", "small", "base"])
    parser.add_argument("--sample_count", type=int, default=3)
    parser.add_argument("--temperature",  type=float, default=1.0)
    parser.add_argument("--top_p",        type=float, default=0.9)
    parser.add_argument("--no_plot",      action="store_true")
    parser.add_argument("--save_csv",     action="store_true")
    parser.add_argument("--start_idx",    type=int, default=None,
                        help="Start index in dataset (default: last available window)")
    args = parser.parse_args()

    tok_id, model_id, max_context = MODEL_IDS[args.model_size]
    lookback = min(args.lookback, max_context)

    print(f"Loading Kronos-{args.model_size} model...")
    tokenizer = KronosTokenizer.from_pretrained(tok_id)
    model = Kronos.from_pretrained(model_id)
    predictor = KronosPredictor(model, tokenizer, max_context=max_context)
    print("Model loaded.")

    print(f"Loading BTC/USDT {args.timeframe} data...")
    df = load_data(args.timeframe)
    print(f"  Dataset: {len(df)} rows, {df['timestamps'].iloc[0]} → {df['timestamps'].iloc[-1]}")

    # Select window: last available by default
    if args.start_idx is not None:
        start = args.start_idx
    else:
        start = len(df) - lookback - args.pred_len

    if start < 0:
        raise ValueError(f"Not enough data: need {lookback + args.pred_len} rows, have {len(df)}")

    end_of_context = start + lookback
    end_of_pred    = end_of_context + args.pred_len

    x_df        = df.loc[start:end_of_context - 1, ["open", "high", "low", "close", "volume", "amount"]]
    x_timestamp = df.loc[start:end_of_context - 1, "timestamps"]
    y_timestamp = df.loc[end_of_context:end_of_pred - 1, "timestamps"]

    print(f"\nPredicting {args.pred_len} × {args.timeframe} bars "
          f"from {x_timestamp.iloc[-1]} onwards...")

    pred_df = predictor.predict(
        df=x_df,
        x_timestamp=x_timestamp,
        y_timestamp=y_timestamp,
        pred_len=args.pred_len,
        T=args.temperature,
        top_p=args.top_p,
        sample_count=args.sample_count,
        verbose=True,
    )

    print("\n--- Forecast (close price) ---")
    print(pred_df[["close"]].to_string())

    last_close = x_df["close"].iloc[-1]
    pred_close = pred_df["close"].iloc[-1]
    direction  = "UP" if pred_close > last_close else "DOWN"
    pct_change = (pred_close - last_close) / last_close * 100
    print(f"\nLast close: ${last_close:,.2f}")
    print(f"Forecast end: ${pred_close:,.2f}  ({pct_change:+.2f}%)  → {direction}")

    if args.save_csv:
        out_path = os.path.join(DATA_DIR, f"btc_{args.timeframe}_prediction.csv")
        pred_df.to_csv(out_path, index=False)
        print(f"\nPrediction saved → {out_path}")

    if not args.no_plot:
        df_hist = df.loc[start:end_of_pred - 1].reset_index(drop=True)
        plot_prediction(df_hist, pred_df, args.timeframe, args.pred_len)


if __name__ == "__main__":
    main()
