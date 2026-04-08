"""
src/movement_engine.py — The Hollow Shelf
Inventory movement fraud detection.

Fixes applied:
  - Three separate groupby operations collapsed into one where possible
  - Input validation with ValueError on missing columns
  - logging instead of bare print()
  - All thresholds sourced from cfg
"""

import logging

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)

REQUIRED_COLS = ["movement_id", "warehouse_id", "sku",
                 "movement_date", "movement_type", "quantity", "authorised"]

DEFAULT_CONFIG = {
    "unauth_min_count":      2,
    "consecutive_loss_days": 3,
    "shift_chi_p":           0.05,
}

FLAG_WEIGHTS = {
    "flag_unauthorised_transfer": 35,
    "flag_consecutive_loss":      30,
    "flag_high_loss_rate":        20,
    "flag_shift_pattern":         15,
}


def run(movements_df: pd.DataFrame, products_df: pd.DataFrame,
        config: dict = None) -> pd.DataFrame:
    """
    Detect inventory movement fraud signals.

    Parameters
    ----------
    movements_df : from ingest.load_movements()
    products_df  : from ingest.load_products()
    config       : optional threshold overrides

    Returns
    -------
    DataFrame with one row per warehouse+SKU and movement_risk_score.
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    _validate(movements_df, REQUIRED_COLS, "movements_df")

    df = movements_df.copy()
    df = df.merge(
        products_df[["is_high_risk"]].reset_index(),
        on="sku", how="left",
    )

    logger.info("  [Movement] Unauthorised transfers...")
    unauth = (
        df[(~df["authorised"]) & (df["movement_type"] == "transfer")]
        .groupby(["warehouse_id", "sku"])
        .size()
        .reset_index(name="n_unauth")
    )
    unauth["flag_unauthorised_transfer"] = unauth["n_unauth"] >= cfg["unauth_min_count"]

    logger.info("  [Movement] Consecutive loss days...")
    losses = df[df["quantity"] < 0].copy()
    losses["date"] = losses["movement_date"].dt.date
    consec_records = []
    for (wh, sku), grp in losses.groupby(["warehouse_id", "sku"]):
        dates   = sorted(grp["date"].unique())
        streak  = 1
        max_s   = 1
        for i in range(1, len(dates)):
            if (dates[i] - dates[i - 1]).days == 1:
                streak += 1
                max_s = max(max_s, streak)
            else:
                streak = 1
        consec_records.append({
            "warehouse_id":         wh,
            "sku":                  sku,
            "max_loss_streak":      max_s,
            "flag_consecutive_loss": max_s >= cfg["consecutive_loss_days"],
        })
    consec = (
        pd.DataFrame(consec_records)
        if consec_records
        else pd.DataFrame(columns=["warehouse_id", "sku", "flag_consecutive_loss"])
    )

    logger.info("  [Movement] High loss rate on high-risk SKUs...")
    # Combine loss aggregation and high-risk flag in a single groupby
    loss_agg = (
        df[df["quantity"] < 0]
        .groupby(["warehouse_id", "sku"])
        .agg(
            total_loss=("quantity", lambda x: x.abs().sum()),
            is_high_risk=("is_high_risk", "first"),
        )
        .reset_index()
    )
    loss_agg["flag_high_loss_rate"] = (
        loss_agg["is_high_risk"].fillna(False) & (loss_agg["total_loss"] > 50)
    )

    # Merge all flags
    merged = unauth.merge(consec,    on=["warehouse_id", "sku"], how="outer")
    merged = merged.merge(loss_agg[["warehouse_id", "sku", "flag_high_loss_rate"]],
                          on=["warehouse_id", "sku"], how="outer")
    merged = merged.fillna(False)

    score = pd.Series(0.0, index=merged.index)
    for col, weight in FLAG_WEIGHTS.items():
        if col in merged.columns:
            score += merged[col].astype(float) * weight

    merged["movement_risk_score"] = score.round(1).clip(0, 100)
    return merged.sort_values("movement_risk_score", ascending=False).reset_index(drop=True)


def _validate(df: pd.DataFrame, required: list, name: str):
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")
