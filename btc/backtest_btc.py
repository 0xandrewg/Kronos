"""
Walk-forward backtest of Kronos BTC/USDT directional accuracy.

For each window, the model predicts `pred_len` bars ahead.
We check whether the final predicted close is in the right direction vs. actual.

Usage:
    python backtest_btc.py --timeframe 1h --n_windows 50 --pred_len 12

Options:
    --timeframe   : 1h, 4h, or 1d  (default: 1h)
    --lookback    : context bars fed to model  (default: 400)
    --pred_len    : bars to forecast per window (default: 12)
    --n_windows   : number of walk-forward windows (default: 50)
    --stride      : bars to advance between windows (default: pred_len)
    --model_size  : mini | small | base  (default: small)
    --sample_count: prediction samples to average (default: 1)
    --temperature : sampling temperature (default: 1.0)
    --top_p       : nucleus sampling threshold (default: 0.9)
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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


def run_backtest(predictor, df: pd.DataFrame, lookback: int, pred_len: int,
                 n_windows: int, stride: int, temperature: float, top_p: float,
                 sample_count: int) -> pd.DataFrame:
    total_needed = lookback + pred_len
    max_start = len(df) - total_needed
    if max_start < 0:
        raise ValueError(f"Not enough data for even one window (need {total_needed}, have {len(df)})")

    starts = list(range(max_start - (n_windows - 1) * stride, max_start + 1, stride))
    starts = [s for s in starts if s >= 0][-n_windows:]

    results = []
    for i, start in enumerate(starts):
        end_ctx  = start + lookback
        end_pred = end_ctx + pred_len

        x_df        = df.loc[start:end_ctx - 1, ["open", "high", "low", "close", "volume", "amount"]]
        x_timestamp = df.loc[start:end_ctx - 1, "timestamps"]
        y_timestamp = df.loc[end_ctx:end_pred - 1, "timestamps"]

        actual_end_close   = df.loc[end_pred - 1, "close"]
        context_last_close = df.loc[end_ctx - 1, "close"]

        try:
            pred_df = predictor.predict(
                df=x_df,
                x_timestamp=x_timestamp,
                y_timestamp=y_timestamp,
                pred_len=pred_len,
                T=temperature,
                top_p=top_p,
                sample_count=sample_count,
                verbose=False,
            )
            pred_end_close = pred_df["close"].iloc[-1]
        except Exception as e:
            print(f"  Window {i+1}/{len(starts)} failed: {e}")
            continue

        actual_dir  = int(actual_end_close   > context_last_close)
        pred_dir    = int(pred_end_close      > context_last_close)
        correct     = int(actual_dir == pred_dir)
        pct_err     = abs(pred_end_close - actual_end_close) / actual_end_close * 100

        print(f"  [{i+1:>3}/{len(starts)}] ts={x_timestamp.iloc[-1].strftime('%Y-%m-%d %H:%M')} "
              f"actual=${actual_end_close:,.0f} pred=${pred_end_close:,.0f} "
              f"dir={'✓' if correct else '✗'}  err={pct_err:.2f}%")

        results.append({
            "window":        i + 1,
            "context_end":   x_timestamp.iloc[-1],
            "last_close":    context_last_close,
            "actual_close":  actual_end_close,
            "pred_close":    pred_end_close,
            "actual_dir":    actual_dir,
            "pred_dir":      pred_dir,
            "correct":       correct,
            "pct_err":       pct_err,
        })

    return pd.DataFrame(results)


def print_summary(results: pd.DataFrame):
    n = len(results)
    accuracy = results["correct"].mean() * 100
    avg_err  = results["pct_err"].mean()
    up_acc   = results[results["actual_dir"] == 1]["correct"].mean() * 100
    dn_acc   = results[results["actual_dir"] == 0]["correct"].mean() * 100

    print("\n" + "=" * 50)
    print("BACKTEST RESULTS")
    print("=" * 50)
    print(f"Windows tested:      {n}")
    print(f"Directional accuracy: {accuracy:.1f}%")
    print(f"  Up accuracy:        {up_acc:.1f}%")
    print(f"  Down accuracy:      {dn_acc:.1f}%")
    print(f"Mean abs price error: {avg_err:.2f}%")
    print("=" * 50)


def plot_results(results: pd.DataFrame, timeframe: str):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    fig.suptitle(f"Kronos BTC/USDT {timeframe.upper()} Walk-Forward Backtest", fontsize=13, fontweight="bold")

    ax1.plot(results["context_end"], results["actual_close"], label="Actual", color="steelblue", linewidth=1.2)
    ax1.plot(results["context_end"], results["pred_close"],   label="Predicted", color="tomato", linewidth=1.2, linestyle="--")
    ax1.set_ylabel("BTC Close (USDT)", fontsize=11)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    cumulative_acc = results["correct"].expanding().mean() * 100
    ax2.plot(results["context_end"], cumulative_acc, color="green", linewidth=1.5)
    ax2.axhline(y=50, color="gray", linestyle=":", linewidth=1, label="50% baseline")
    ax2.set_ylabel("Cumulative Directional Accuracy (%)", fontsize=11)
    ax2.set_ylim(0, 100)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Walk-forward BTC backtest with Kronos")
    parser.add_argument("--timeframe",    default="1h",    choices=["1h", "4h", "1d"])
    parser.add_argument("--lookback",     type=int, default=400)
    parser.add_argument("--pred_len",     type=int, default=12)
    parser.add_argument("--n_windows",    type=int, default=50)
    parser.add_argument("--stride",       type=int, default=None)
    parser.add_argument("--model_size",   default="small", choices=["mini", "small", "base"])
    parser.add_argument("--sample_count", type=int, default=1)
    parser.add_argument("--temperature",  type=float, default=1.0)
    parser.add_argument("--top_p",        type=float, default=0.9)
    parser.add_argument("--no_plot",      action="store_true")
    parser.add_argument("--save_csv",     action="store_true")
    args = parser.parse_args()

    stride = args.stride or args.pred_len

    tok_id, model_id, max_context = MODEL_IDS[args.model_size]
    lookback = min(args.lookback, max_context)

    print(f"Loading Kronos-{args.model_size}...")
    tokenizer = KronosTokenizer.from_pretrained(tok_id)
    model     = Kronos.from_pretrained(model_id)
    predictor = KronosPredictor(model, tokenizer, max_context=max_context)

    df = load_data(args.timeframe)
    print(f"Dataset: {len(df)} rows  {df['timestamps'].iloc[0]} → {df['timestamps'].iloc[-1]}\n")

    print(f"Running {args.n_windows} walk-forward windows "
          f"({args.timeframe}, lookback={lookback}, pred_len={args.pred_len}, stride={stride})...\n")

    results = run_backtest(
        predictor, df,
        lookback=lookback,
        pred_len=args.pred_len,
        n_windows=args.n_windows,
        stride=stride,
        temperature=args.temperature,
        top_p=args.top_p,
        sample_count=args.sample_count,
    )

    if results.empty:
        print("No results produced.")
        return

    print_summary(results)

    if args.save_csv:
        out_path = os.path.join(DATA_DIR, f"btc_{args.timeframe}_backtest.csv")
        results.to_csv(out_path, index=False)
        print(f"Results saved → {out_path}")

    if not args.no_plot:
        plot_results(results, args.timeframe)


if __name__ == "__main__":
    main()
