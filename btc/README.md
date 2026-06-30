# BTC/USDT Prediction with Kronos

Zero-shot and fine-tunable BTC price forecasting using pretrained Kronos models.

## Quick Start

### 1. Install extra dependency

```bash
pip install ccxt
```

### 2. Fetch BTC/USDT data from Binance

```bash
python fetch_btc_data.py
```

Downloads ~2 years of 1h/4h candles and ~5 years of 1d candles into `btc/data/`.

### 3. Run a prediction

```bash
# Forecast next 48 hours (1h timeframe, Kronos-small)
python predict_btc.py --timeframe 1h --pred_len 48

# Forecast next 14 days (daily timeframe, larger model)
python predict_btc.py --timeframe 1d --pred_len 14 --model_size base

# Save prediction to CSV
python predict_btc.py --timeframe 4h --pred_len 30 --save_csv
```

### 4. Run a walk-forward backtest

```bash
# 50 windows of 12-bar directional accuracy on 1h data
python backtest_btc.py --timeframe 1h --pred_len 12 --n_windows 50

# 4h timeframe, 30-bar horizon, 100 windows
python backtest_btc.py --timeframe 4h --pred_len 30 --n_windows 100
```

## Fine-Tuning on BTC Data

After fetching data, update paths in the config and run:

```bash
cd ../finetune_csv
# Edit configs/config_btc_1h.yaml → set data_path and base_path
python train_sequential.py --config configs/config_btc_1h.yaml
```

Then use the fine-tuned model:

```python
from model import Kronos, KronosTokenizer, KronosPredictor

tokenizer = KronosTokenizer.from_pretrained("finetune_csv/finetuned/btc_1h/tokenizer/best_model")
model     = Kronos.from_pretrained("finetune_csv/finetuned/btc_1h/basemodel/best_model")
predictor = KronosPredictor(model, tokenizer, max_context=512)
```

## Model Options

| `--model_size` | Parameters | Context | Notes |
|---|---|---|---|
| `mini`  | 4.1M  | 2048 | Fastest, good for long sequences |
| `small` | 24.7M | 512  | Recommended default |
| `base`  | 102M  | 512  | Best accuracy, needs more VRAM |

## Data Format

The scripts expect standard Kronos CSV format:

```
timestamps,open,high,low,close,volume,amount
2023-01-01 00:00:00,16541.0,16600.0,16510.0,16580.0,1234.5,20451230.0
...
```

`amount` = `close × volume` (computed automatically by `fetch_btc_data.py`).
