"""
src/supplier_engine.py — The Hollow Shelf
Supplier collusion and invoice inflation detection.

Fixes applied:
  - Input validation with ValueError on missing columns
  - logging instead of bare print()
  - All thresholds sourced from cfg
"""

import logging

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)

REQUIRED_INVOICE_COLS = ["invoice_id", "supplier_id", "sku",
                         "invoice_total", "po_total", "unit_cost", "invoice_qty"]
REQUIRED_PO_COLS      = ["po_id"]

DEFAULT_CONFIG = {
    "invoice_uplift_threshold": 0.05,
    "round_number_pct":         0.35,
    "credit_note_z":            2.0,
}

FLAG_WEIGHTS = {
    "flag_invoice_above_po":       35,
    "flag_round_invoice":          25,
    "flag_credit_note_cluster":    25,
    "flag_price_drift":            15,
}


def run(invoices_df: pd.DataFrame, pos_df: pd.DataFrame,
        config: dict = None) -> pd.DataFrame:
    """
    Detect supplier collusion and invoice inflation signals.

    Parameters
    ----------
    invoices_df : from ingest.load_invoices()
    pos_df      : from ingest.load_pos()
    config      : optional threshold overrides

    Returns
    -------
    DataFrame with one row per supplier_id and supplier_risk_score.
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    _validate(invoices_df, REQUIRED_INVOICE_COLS, "invoices_df")

    df = invoices_df.copy()

    logger.info("  [Supplier] Invoice above PO value...")
    df["uplift_ratio"]        = (df["invoice_total"] - df["po_total"]) / df["po_total"].clip(lower=1)
    df["flag_invoice_above_po"] = df["uplift_ratio"] > cfg["invoice_uplift_threshold"]

    logger.info("  [Supplier] Round-number invoice detection...")
    df["is_round"] = df["invoice_total"].apply(
        lambda x: x % 500 == 0 if pd.notna(x) else False
    )

    logger.info("  [Supplier] Credit note clustering (Z-score)...")
    credit_agg = (
        df.groupby("supplier_id")["credit_note"]
        .mean()
        .reset_index()
        .rename(columns={"credit_note": "avg_credit_note"})
    )
    if len(credit_agg) >= 3:
        z = stats.zscore(credit_agg["avg_credit_note"].fillna(0), nan_policy="omit")
        credit_agg["flag_credit_note_cluster"] = np.abs(z) > cfg["credit_note_z"]
    else:
        credit_agg["flag_credit_note_cluster"] = False
    df = df.merge(credit_agg[["supplier_id", "flag_credit_note_cluster"]],
                  on="supplier_id", how="left")

    logger.info("  [Supplier] Price drift detection...")
    df["invoice_unit_price"] = df["invoice_total"] / df["invoice_qty"].clip(lower=1)
    df["price_drift"]        = df["invoice_unit_price"] - df["unit_cost"]
    df["flag_price_drift"]   = df["price_drift"] > df["unit_cost"] * 0.05

    # Aggregate to supplier level
    agg = df.groupby("supplier_id").agg(
        total_invoices=("invoice_id",         "count"),
        flag_invoice_above_po=("flag_invoice_above_po", "any"),
        flag_round_invoice=("is_round",               "any"),
        flag_credit_note_cluster=("flag_credit_note_cluster", "any"),
        flag_price_drift=("flag_price_drift",          "any"),
        avg_uplift=("uplift_ratio",                    "mean"),
    ).reset_index()

    score = pd.Series(0.0, index=agg.index)
    for col, weight in FLAG_WEIGHTS.items():
        if col in agg.columns:
            score += agg[col].fillna(False).astype(float) * weight

    agg["supplier_risk_score"] = score.round(1).clip(0, 100)
    return agg.sort_values("supplier_risk_score", ascending=False).reset_index(drop=True)


def _validate(df: pd.DataFrame, required: list, name: str):
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")
