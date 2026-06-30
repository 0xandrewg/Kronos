"""
End-to-end BTC prediction pipeline demo using randomly initialized Kronos models.

This script proves the full pipeline works without requiring internet access or
pretrained weights. Replace with from_pretrained() calls when running locally.

Usage:
    python demo_btc_pipeline.py
"""

import sys
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt

sys.path.insert(0, "/root/.local/lib/python3.11/site-packages")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from model import Kronos, KronosTokenizer, KronosPredictor

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
OUT_DIR  = os.path.join(os.path.dirname(__file__), "output")


def make_tiny_tokenizer() -> KronosTokenizer:
    """Tiny KronosTokenizer with random weights for pipeline testing."""
    return KronosTokenizer(
        d_in=6,
        d_model=64,
        n_heads=4,
        ff_dim=128,
        n_enc_layers=2,
        n_dec_layers=2,
        ffn_dropout_p=0.0,
        attn_dropout_p=0.0,
        resid_dropout_p=0.0,
        s1_bits=8,
        s2_bits=8,
        beta=1.0,
        gamma0=0.1,
        gamma=0.1,
        zeta=1.0,
        group_size=1,
    ).eval()


def make_tiny_predictor() -> Kronos:
    """Tiny Kronos predictor with random weights for pipeline testing."""
    return Kronos(
        s1_bits=8,
        s2_bits=8,
        n_layers=2,
        d_model=64,
        n_heads=4,
        ff_dim=128,
        ffn_dropout_p=0.0,
        attn_dropout_p=0.0,
        resid_dropout_p=0.0,
        token_dropout_p=0.0,
        learn_te=False,
    ).eval()


def load_btc(timeframe: str) -> pd.DataFrame:
    path = os.path.join(DATA_DIR, f"btc_{timeframe}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Run generate_synthetic_btc.py first (missing {path})")
    df = pd.read_csv(path)
    df["timestamps"] = pd.to_datetime(df["timestamps"])
    return df


def run_demo(timeframe: str = "1h", lookback: int = 128, pred_len: int = 24):
    print(f"\n{'='*55}")
    print(f" Kronos BTC Pipeline Demo  [{timeframe} | look={lookback} | pred={pred_len}]")
    print(f"{'='*55}")

    print("Initializing tiny random-weight models...")
    tokenizer = make_tiny_tokenizer()
    model     = make_tiny_predictor()
    predictor = KronosPredictor(model, tokenizer, max_context=256)
    print("  Models ready (random weights — swap with from_pretrained() locally).")

    df = load_btc(timeframe)
    print(f"  Loaded {len(df)} rows of BTC/USDT {timeframe} data.")

    start       = len(df) - lookback - pred_len
    end_ctx     = start + lookback
    end_pred    = end_ctx + pred_len

    x_df        = df.loc[start:end_ctx - 1, ["open", "high", "low", "close", "volume", "amount"]]
    x_timestamp = df.loc[start:end_ctx - 1, "timestamps"]
    y_timestamp = df.loc[end_ctx:end_pred - 1, "timestamps"]
    y_actual    = df.loc[end_ctx:end_pred - 1, "close"].values

    print(f"\nRunning autoregressive inference for {pred_len} bars...")
    pred_df = predictor.predict(
        df=x_df,
        x_timestamp=x_timestamp,
        y_timestamp=y_timestamp,
        pred_len=pred_len,
        T=1.0,
        top_p=0.9,
        sample_count=1,
        verbose=True,
    )

    last_close = x_df["close"].iloc[-1]
    pred_close = pred_df["close"].iloc[-1]
    actual_end = y_actual[-1]
    direction  = "UP  ↑" if pred_close > last_close else "DOWN ↓"
    pct_chg    = (pred_close - last_close) / last_close * 100

    print(f"\n--- Results ---")
    print(f"  Context end close : ${last_close:>12,.2f}")
    print(f"  Predicted close   : ${pred_close:>12,.2f}  ({pct_chg:+.2f}%) → {direction}")
    print(f"  Actual close      : ${actual_end:>12,.2f}  (ground truth, for reference)")

    # Save chart
    os.makedirs(OUT_DIR, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    fig.suptitle(f"BTC/USDT Kronos Demo — {timeframe.upper()} — random weights", fontsize=13)

    hist = df.loc[start:end_pred - 1].reset_index(drop=True)
    ax1.plot(hist.index[:lookback],           hist["close"].iloc[:lookback],  color="steelblue", label="Historical")
    ax1.plot(hist.index[lookback:],           hist["close"].iloc[lookback:],  color="gray",      label="Actual future", linestyle=":")
    ax1.plot(range(lookback, lookback + pred_len), pred_df["close"].values,   color="tomato",    label="Predicted",     linestyle="--")
    ax1.axvline(x=lookback, color="gray", linestyle=":", linewidth=1)
    ax1.set_ylabel("Close (USDT)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.bar(range(lookback),           hist["volume"].iloc[:lookback], color="steelblue", alpha=0.5, label="Historical")
    ax2.bar(range(lookback, lookback + pred_len), pred_df["volume"].values, color="tomato", alpha=0.5, label="Predicted")
    ax2.axvline(x=lookback, color="gray", linestyle=":", linewidth=1)
    ax2.set_ylabel("Volume")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    chart_path = os.path.join(OUT_DIR, f"btc_{timeframe}_demo.png")
    plt.tight_layout()
    plt.savefig(chart_path, dpi=120)
    plt.close()
    print(f"\n  Chart saved → {chart_path}")
    print(f"{'='*55}\n")

    return pred_df


if __name__ == "__main__":
    for tf, lb, pl in [("1h", 128, 24), ("4h", 128, 14), ("1d", 100, 10)]:
        run_demo(tf, lb, pl)

    print("Pipeline demo complete.")
    print("To use real predictions locally:")
    print("  1. pip install ccxt && python fetch_btc_data.py")
    print("  2. Edit predict_btc.py to use KronosTokenizer/Kronos.from_pretrained()")
    print("  3. python predict_btc.py --timeframe 1h --pred_len 48")
