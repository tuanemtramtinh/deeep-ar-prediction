# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

A time-series forecasting pipeline that uses the **DeepAR** model (via PyTorch Forecasting + PyTorch Lightning) to predict product inventory `units_sold`. Single-file project: all logic lives in `inventory-prediction.py`.

## Setup & Running

```bash
# Activate the virtual environment (Python 3.12)
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run with defaults (reads train.csv / test.csv, writes test_predictions.csv + charts)
python3 inventory-prediction.py

# Run with custom parameters
python3 inventory-prediction.py \
  --train_csv train.csv \
  --test_csv test.csv \
  --output_csv test_predictions.csv \
  --chart_png real_vs_predicted.png \
  --chart_per_product_png real_vs_predicted_by_product.png \
  --max_epochs 5 \
  --batch_size 128 \
  --encoder_length 90 \
  --learning_rate 0.005 \
  --top_n_products_for_chart 12
```

There are no automated tests. Validation is done by inspecting printed metrics (MAE, RMSE, WAPE, sMAPE) and the generated chart PNGs after a run.

## Architecture

### Data Flow

```
Raw CSV → normalize_columns() → validate → aggregate_daily_product()
  → add_time_index() → determine_feature_roles() → add lag features
  → TimeSeriesDataSet → DeepAR → predictions → metrics + CSV + charts
```

All orchestration is in `main()` (line ~516). Helper functions are defined in the same file above it.

### Key Functions

| Function | Purpose |
|----------|---------|
| `read_and_prepare_raw()` | Load, validate, and type-cast a CSV; required columns: `date`, `product_id`, `units_sold` |
| `aggregate_daily_product()` | Group by date+product, sum numeric cols, take mode for categoricals |
| `determine_feature_roles()` | Auto-classify columns into static_categoricals, static_reals, time_varying_known, time_varying_unknown |
| `validate_future_known_features()` | Ensure test set contains all time-varying known features from train |
| `compute_metrics()` | Return MAE, RMSE, WAPE, sMAPE for predictions vs actuals |
| `save_real_vs_predicted_chart()` | Daily-aggregated total chart |
| `save_real_vs_predicted_by_product_chart()` | Per-product subplot chart |

### Model

- **Type:** DeepAR (autoregressive RNN)
- **Hidden size:** 32, **RNN layers:** 2, **Dropout:** 0.1
- **Normalization:** Group-wise per `product_id`
- **Lag features added automatically:** 1, 7, 14 days of `units_sold`
- **Temporal features added automatically:** `day_of_week`, `month`, `day_of_month`
- **Accelerator:** `"auto"` — uses GPU if available
- Training logs saved to `lightning_logs/`

### Input Data Format

Required columns (case/space-insensitive — normalized to snake_case internally):
- `date` — parseable date string
- `product_id` — string identifier (e.g. `P0001`)
- `units_sold` — numeric

Optional columns detected automatically: `seasonality`, `category`, `holiday_promotion`

### Constraints

- All products in the test set must share the **same forecast horizon** (number of unique test dates per product must be equal).
- Minimum training history per product: `14 + prediction_length` days.
- `encoder_length` is dynamically capped to available history if shorter than the default.

## Known Hardcoded Values

- `save_real_vs_predicted_by_product_chart()` line ~237: preferred products hardcoded to `["P0001", "P0002", "P0003"]`
- Same function lines ~246–249: date range for the per-product chart is hardcoded to `2023-08-08` – `2023-10-06`
