"""
src/grv_engine.py — The Hollow Shelf
GRV (Goods Received Voucher) integrity detection.

Fixes applied:
  - Input validation with ValueError on missing columns
  - logging instead of bare print()
  - All thresholds sourced from cfg (no hardcoded values in logic)
"""

import logging

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)

REQUIRED_GRV_COLS = ["grv_id", "po_id", "warehouse_id", "sku",
                     "received_hour", "grv_quantity", "po_quantity", "receiving_clerk"]
REQUIRED_PO_COLS  = ["po_id", "quantity"]

DEFAULT_CONFIG = {
    "short_receipt_pct":     0.10,
    "after_hours_start":     18,
    "clerk_z_threshold":     2.0,
    "duplicate_window_days": 1,
}

FLAG_WEIGHTS = {
    "flag_short_receipt":    30,
    "flag_after_hours_grv":  20,
    "flag_clerk_anomaly":    30,
    "flag_orphan_grv":       20,
}


def run(grvs_df: pd.DataFrame, pos_df: pd.DataFrame,
        config: dict = None) -> pd.DataFrame:
    """
    Detect GRV integrity fraud signals.

    Parameters
    ----------
    grvs_df : from ingest.load_grvs()
    pos_df  : from ingest.load_pos()
    config  : optional threshold overrides

    Returns
    -------
    DataFrame with one row per warehouse+SKU and grv_risk_score.
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    _validate(grvs_df, REQUIRED_GRV_COLS, "grvs_df")
    _validate(pos_df,  REQUIRED_PO_COLS,  "pos_df")

    df = grvs_df.merge(
        pos_df[["po_id", "quantity"]].rename(columns={"quantity": "po_qty_check"}),
        on="po_id", how="left",
    )

    logger.info("  [GRV] Short-receipt detection...")
    df["recv_ratio"]         = df["grv_quantity"] / df["po_quantity"].clip(lower=1)
    df["flag_short_receipt"] = df["recv_ratio"] < (1 - cfg["short_receipt_pct"])

    logger.info("  [GRV] After-hours receiving...")
    df["flag_after_hours_grv"] = df["received_hour"] >= cfg["after_hours_start"]

    logger.info("  [GRV] Orphan GRV (no matching PO)...")
    valid_pos             = set(pos_df["po_id"])
    df["flag_orphan_grv"] = ~df["po_id"].isin(valid_pos)

    logger.info("  [GRV] Clerk anomaly (short-receipt rate Z-score)...")
    clerk_stats = df.groupby("receiving_clerk").agg(
        total_grvs=("grv_id", "count"),
        short_count=("flag_short_receipt", "sum"),
    ).reset_index()
    clerk_stats["short_rate"] = clerk_stats["short_count"] / clerk_stats["total_grvs"].clip(lower=1)

    if len(clerk_stats) >= 3:
        z = stats.zscore(clerk_stats["short_rate"].fillna(0), nan_policy="omit")
        clerk_stats["flag_clerk_anomaly"] = np.abs(z) > cfg["clerk_z_threshold"]
    else:
        clerk_stats["flag_clerk_anomaly"] = False

    df = df.merge(
        clerk_stats[["receiving_clerk", "flag_clerk_anomaly"]],
        on="receiving_clerk", how="left",
    )
    df["flag_clerk_anomaly"] = df["flag_clerk_anomaly"].fillna(False)

    # Aggregate to warehouse + SKU level
    agg = df.groupby(["warehouse_id", "sku"]).agg(
        total_grvs=("grv_id", "count"),
        flag_short_receipt=("flag_short_receipt",  "any"),
        flag_after_hours_grv=("flag_after_hours_grv", "any"),
        flag_orphan_grv=("flag_orphan_grv",        "any"),
        flag_clerk_anomaly=("flag_clerk_anomaly",   "any"),
        avg_recv_ratio=("recv_ratio",               "mean"),
    ).reset_index()

    score = pd.Series(0.0, index=agg.index)
    for col, weight in FLAG_WEIGHTS.items():
        if col in agg.columns:
            score += agg[col].fillna(False).astype(float) * weight

    agg["grv_risk_score"] = score.round(1).clip(0, 100)
    return agg.sort_values("grv_risk_score", ascending=False).reset_index(drop=True)


def _validate(df: pd.DataFrame, required: list, name: str):
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")
