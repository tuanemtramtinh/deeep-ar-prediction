"""
DeepAR inventory forecasting — one model per (item, horizon).

Source : filtered_clean_data.csv
Outputs: charts/forecast_total_<item_id>_<horizon>d.png  (per item, per horizon)
         charts/forecast_total_<item_id>_all.png        (per item, all horizons)
         summary_item_level.csv
"""
import re
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightning.pytorch import Trainer, seed_everything
from pytorch_forecasting import TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.models import DeepAR

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────
DATA_PATH    = Path("filtered_clean_data.csv")
CHARTS_DIR   = Path("charts")
METRICS_PATH = Path("summary_item_level.csv")

ID_COL     = "item_id"
TARGET_COL = "sales"

HORIZONS      = [1, 7, 30]
TEST_DAYS     = 60
MAX_EPOCHS    = 5
BATCH_SIZE    = 64
ENCODER_LEN   = 60       # days of lookback context fed to the RNN encoder
LEARNING_RATE = 5e-3

# Columns from filtered_clean_data.csv (after to_snake_case)
CATEGORICAL_COVARIATES = ["weekday", "month", "promo"]
REAL_COVARIATES = ["price"]


# ─────────────────────────────────────────────────────────────────
# UTILITIES
# ─────────────────────────────────────────────────────────────────
def to_snake_case(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.strip().lower()).strip("_")


def calculate_wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    d = np.sum(np.abs(y_true))
    return float(np.sum(np.abs(y_true - y_pred)) / d) if d > 0 else float("nan")


def calculate_smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    d = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    return float(100.0 * np.mean(np.where(d > 0, np.abs(y_true - y_pred) / d, 0.0)))


# ─────────────────────────────────────────────────────────────────
# CHART
# ─────────────────────────────────────────────────────────────────
def plot_single_horizon(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    item_id: str,
    horizon: int,
) -> None:
    """Save charts/forecast_total_<item_id>_<horizon>d.png for one horizon."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    if len(y_true) == 0 or len(y_pred) == 0:
        print(f"   Skip chart (no valid points): item={item_id} h={horizon}d")
        return

    plot_len = min(60, len(y_true), len(y_pred))
    y_true = y_true[-plot_len:]
    y_pred = y_pred[-plot_len:]
    x = np.arange(plot_len)

    fig, ax = plt.subplots(1, 1, figsize=(14, 6))
    fig.suptitle(
        f"Inventory Forecast — Item {item_id} (h={horizon}d)",
        fontsize=16, fontweight="bold",
    )

    ax.plot(x, y_true, label="Actual",    color="#1f77b4", linewidth=2)
    ax.plot(x, y_pred, label="Predicted", color="#ff7f0e", linestyle="--", linewidth=2)
    ax.set_title("Last 60 steps of test set", fontsize=12, fontweight="bold", loc="left")
    ax.set_ylabel("Units Sold", fontsize=11)
    ax.set_xlabel("Step", fontsize=12)
    ax.legend(loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()

    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    path = CHARTS_DIR / f"forecast_total_{item_id}_{horizon}d.png"
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"   Saved: {path}")


def plot_combined_horizons(
    predictions_by_horizon: dict,
    item_id: str,
) -> None:
    """Save charts/forecast_total_<item_id>_all.png with 3 subplots (one per horizon)."""
    fig, axes = plt.subplots(3, 1, figsize=(14, 12))
    fig.suptitle(
        f"Inventory Forecast — Item {item_id}",
        fontsize=16, fontweight="bold",
    )

    for ax, horizon in zip(axes, sorted(predictions_by_horizon)):
        y_true = np.asarray(predictions_by_horizon[horizon]["y_true"], dtype=float)
        y_pred = np.asarray(predictions_by_horizon[horizon]["y_pred"], dtype=float)
        mask = np.isfinite(y_true) & np.isfinite(y_pred)
        y_true = y_true[mask]
        y_pred = y_pred[mask]
        plot_len = min(60, len(y_true), len(y_pred))
        y_true = y_true[-plot_len:]
        y_pred = y_pred[-plot_len:]
        x = np.arange(plot_len)
        ax.plot(x, y_true, label="Actual",    color="#1f77b4", linewidth=2)
        ax.plot(x, y_pred, label="Predicted", color="#ff7f0e", linestyle="--", linewidth=2)
        ax.set_title(f"Horizon: {horizon} day(s)", fontsize=12, fontweight="bold", loc="left")
        ax.set_ylabel("Units Sold", fontsize=11)
        ax.legend(loc="upper right")
        ax.grid(True, linestyle="--", alpha=0.5)

    axes[-1].set_xlabel("Step (last 60 of test set)", fontsize=12)
    fig.tight_layout()

    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    path = CHARTS_DIR / f"forecast_total_{item_id}_all.png"
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"   Saved: {path}")


# ─────────────────────────────────────────────────────────────────
# PREDICTION EXTRACTION
# ─────────────────────────────────────────────────────────────────
def extract_per_step(
    prediction_result,
    p_data: pd.DataFrame,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return (y_pred, y_true) with one entry per unique test time step.

    Each validation sample ending at encoder time t generates decoder steps
    t+1, …, t+horizon. We aggregate predictions for each decoder step across
    all overlapping windows, then map to actual values at those time steps.
    """
    values = prediction_result.output
    if isinstance(values, (list, tuple)):
        values = values[0]
    preds_np = values.detach().cpu().numpy()   # (n_samples, horizon)
    if preds_np.ndim == 1:
        preds_np = preds_np[:, None]
    if preds_np.ndim == 3:
        preds_np = preds_np[..., 0]

    # result.index["time_idx"] = first decoder step for each sample
    first_step = prediction_result.index["time_idx"].values.astype(int)

    step_to_preds: dict[int, list[float]] = {}
    for i, start_t in enumerate(first_step):
        for j in range(preds_np.shape[1]):
            t = int(start_t + j)
            step_to_preds.setdefault(t, []).append(float(max(preds_np[i, j], 0.0)))

    unique_steps = sorted(step_to_preds)
    y_pred = np.array([np.mean(step_to_preds[t]) for t in unique_steps])

    t2u = dict(zip(p_data["time_idx"].values, p_data[TARGET_COL].values))
    y_true = np.array([t2u.get(t, np.nan) for t in unique_steps])

    mask = ~np.isnan(y_true)
    return y_pred[mask], y_true[mask]


# ─────────────────────────────────────────────────────────────────
# TRAINING + EVALUATION  (one product, one horizon)
# ─────────────────────────────────────────────────────────────────
def train_and_evaluate(
    p_data: pd.DataFrame,
    item_id: str,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    n     = len(p_data)
    split = n - TEST_DAYS

    if split < ENCODER_LEN + horizon + 5 or (n - split) < horizon:
        print(f"    [{item_id} h={horizon:2d}d] skip — insufficient data (n={n})")
        return None

    avail_cats  = [c for c in CATEGORICAL_COVARIATES if c in p_data.columns]
    avail_reals = [c for c in REAL_COVARIATES        if c in p_data.columns]

    # ── Build datasets ─────────────────────────────────────────
    try:
        train_ds = TimeSeriesDataSet(
            p_data[p_data["time_idx"] < split],
            time_idx="time_idx",
            target=TARGET_COL,
            group_ids=[ID_COL],
            min_encoder_length=max(1, ENCODER_LEN // 2),
            max_encoder_length=ENCODER_LEN,
            min_prediction_length=horizon,
            max_prediction_length=horizon,
            time_varying_known_categoricals=avail_cats,
            time_varying_known_reals=avail_reals,
            time_varying_unknown_reals=[TARGET_COL],
            target_normalizer=GroupNormalizer(groups=[ID_COL]),
            add_relative_time_idx=True,
            add_encoder_length=True,
            allow_missing_timesteps=True,
        )
        # Validation: prediction windows that start at or after the split point
        val_ds = TimeSeriesDataSet.from_dataset(
            train_ds, p_data,
            predict=False,
            stop_randomization=True,
            min_prediction_idx=split,
        )
    except Exception as e:
        print(f"    [{item_id} h={horizon:2d}d] dataset error: {e}")
        return None

    if len(train_ds) < 4 or len(val_ds) == 0:
        print(
            f"    [{item_id} h={horizon:2d}d] skip — too few samples "
            f"(train={len(train_ds)}, val={len(val_ds)})"
        )
        return None

    bs       = min(BATCH_SIZE, max(4, len(train_ds) // 2))
    train_dl = train_ds.to_dataloader(train=True,  batch_size=bs, num_workers=0)
    val_dl   = val_ds.to_dataloader(  train=False, batch_size=bs, num_workers=0)

    # ── Model ──────────────────────────────────────────────────
    model = DeepAR.from_dataset(
        train_ds,
        learning_rate=LEARNING_RATE,
        hidden_size=32,
        rnn_layers=2,
        dropout=0.1,
    )
    trainer = Trainer(
        max_epochs=MAX_EPOCHS,
        accelerator="auto",
        devices=1,
        gradient_clip_val=0.1,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        logger=False,
        log_every_n_steps=20,
    )

    try:
        trainer.fit(model, train_dataloaders=train_dl)
    except Exception as e:
        print(f"    [{item_id} h={horizon:2d}d] training error: {e}")
        return None

    # ── Predict ────────────────────────────────────────────────
    try:
        result = model.predict(val_dl, mode="prediction", return_index=True)
    except Exception as e:
        print(f"    [{item_id} h={horizon:2d}d] predict error: {e}")
        return None

    return extract_per_step(result, p_data, horizon)


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────
def main() -> None:
    seed_everything(42, workers=True)

    # ── Load & normalise ───────────────────────────────────────
    print("Loading data...")
    df = pd.read_csv(DATA_PATH)
    df.columns = [to_snake_case(c) for c in df.columns]

    df["date"]        = pd.to_datetime(df["date"], utc=True, errors="coerce")
    df[ID_COL]         = df[ID_COL].astype(str)
    df[TARGET_COL]     = pd.to_numeric(df[TARGET_COL], errors="coerce").fillna(0.0)

    for c in CATEGORICAL_COVARIATES:
        if c in df.columns:
            df[c] = df[c].astype(str).fillna("Unknown")
    for c in REAL_COVARIATES:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

    df = df.sort_values([ID_COL, "date"]).reset_index(drop=True)
    products = sorted(df[ID_COL].unique())
    print(f"Items: {len(products)} | Horizons: {HORIZONS}")

    all_results = []

    # ── Per-product loop ───────────────────────────────────────
    for item_id in products:
        print(f"\n{'─'*52}\nItem: {item_id}")

        p_data = (
            df[df[ID_COL] == item_id]
            .copy()
            .reset_index(drop=True)
        )
        p_data["time_idx"] = np.arange(len(p_data), dtype="int64")

        horizon_preds: dict = {}

        for horizon in HORIZONS:
            out = train_and_evaluate(p_data, item_id, horizon)
            if out is None:
                continue
            y_pred, y_true = out

            mae_val   = float(np.mean(np.abs(y_true - y_pred)))
            rmse_val  = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
            wape_val  = calculate_wape(y_true, y_pred)
            smape_val = calculate_smape(y_true, y_pred)

            print(
                f"    [h={horizon:2d}d] "
                f"MAE={mae_val:.2f}  RMSE={rmse_val:.2f}  "
                f"WAPE={wape_val:.2%}  sMAPE={smape_val:.2f}%"
            )
            all_results.append({
                "Item ID": item_id,
                "Horizon": horizon,
                "MAE": mae_val,
                "RMSE": rmse_val,
                "WAPE": wape_val,
                "sMAPE": smape_val,
            })
            plot_single_horizon(y_true, y_pred, item_id, horizon)
            horizon_preds[horizon] = {"y_true": y_true, "y_pred": y_pred}

        if horizon_preds:
            plot_combined_horizons(horizon_preds, item_id)

    # ── Save metrics ───────────────────────────────────────────
    if all_results:
        results_df = pd.DataFrame(all_results)
        results_df.to_csv(METRICS_PATH, index=False)

        print("\n" + "=" * 52)
        print("TRAINING SUMMARY")
        print("=" * 52)
        print(f"   MAE  (avg) : {results_df['MAE'].mean():.2f}")
        print(f"   RMSE (avg) : {results_df['RMSE'].mean():.2f}")
        print(f"   WAPE (avg) : {results_df['WAPE'].mean():.2%}")
        print(f"   sMAPE(avg) : {results_df['sMAPE'].mean():.2f}%")
        print(f"   Saved: {METRICS_PATH}")
        print("=" * 52)


if __name__ == "__main__":
    main()
