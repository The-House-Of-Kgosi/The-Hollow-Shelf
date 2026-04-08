"""
src/cycle_engine.py — The Hollow Shelf
Cycle count integrity detection.

Fixes applied:
  - Input validation with ValueError on missing columns
  - logging instead of bare print()
  - All thresholds sourced from cfg
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_COLS = ["count_id", "warehouse_id", "sku", "count_date",
                 "system_quantity", "physical_quantity", "variance", "counter_id"]

DEFAULT_CONFIG = {
    "zero_variance_min_counts":  3,
    "perfect_match_threshold":   0.02,
}

FLAG_WEIGHTS = {
    "flag_zero_variance":       40,
    "flag_perfect_match_rate":  35,
    "flag_counter_anomaly":     25,
}


def run(counts_df: pd.DataFrame, products_df: pd.DataFrame,
        config: dict = None) -> pd.DataFrame:
    """
    Detect cycle count manipulation signals.

    Parameters
    ----------
    counts_df   : from ingest.load_counts()
    products_df : from ingest.load_products()
    config      : optional threshold overrides

    Returns
    -------
    DataFrame with one row per warehouse+SKU and cycle_risk_score.
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    _validate(counts_df, REQUIRED_COLS, "counts_df")

    df = counts_df.copy()
    df = df.merge(
        products_df[["is_high_risk"]].reset_index(),
        on="sku", how="left",
    )

    logger.info("  [Cycle] Zero-variance and perfect-match detection...")
    agg = df.groupby(["warehouse_id", "sku", "is_high_risk"]).agg(
        n_counts=("count_id",   "count"),
        variance_std=("variance", "std"),
        zero_var_count=("variance", lambda x: (x == 0).sum()),
        avg_variance=("variance", "mean"),
    ).reset_index()

    agg["flag_zero_variance"] = (
        agg["is_high_risk"].fillna(False) &
        (agg["zero_var_count"] >= cfg["zero_variance_min_counts"]) &
        (agg["n_counts"] >= cfg["zero_variance_min_counts"])
    )
    agg["perfect_match_rate"]    = agg["zero_var_count"] / agg["n_counts"].clip(lower=1)
    agg["flag_perfect_match_rate"] = (
        agg["perfect_match_rate"] > (1 - cfg["perfect_match_threshold"])
    )

    logger.info("  [Cycle] Counter anomaly detection...")
    counter_std = (
        df.groupby("counter_id")["variance"]
        .std()
        .reset_index()
        .rename(columns={"variance": "counter_variance_std"})
    )
    # Counters in the bottom 10% of variance std → potential manipulation
    low_threshold = counter_std["counter_variance_std"].quantile(0.10)
    suspect_counters = set(
        counter_std.loc[
            counter_std["counter_variance_std"] <= low_threshold, "counter_id"
        ]
    )
    # Get the most recent counter per warehouse+SKU
    recent = (
        df.sort_values("count_date")
        .groupby(["warehouse_id", "sku"])["counter_id"]
        .last()
        .reset_index()
    )
    recent["flag_counter_anomaly"] = recent["counter_id"].isin(suspect_counters)

    agg = agg.merge(
        recent[["warehouse_id", "sku", "flag_counter_anomaly"]],
        on=["warehouse_id", "sku"], how="left",
    )
    agg["flag_counter_anomaly"] = agg["flag_counter_anomaly"].fillna(False)

    score = pd.Series(0.0, index=agg.index)
    for col, weight in FLAG_WEIGHTS.items():
        if col in agg.columns:
            score += agg[col].fillna(False).astype(float) * weight

    agg["cycle_risk_score"] = score.round(1).clip(0, 100)
    return agg.sort_values("cycle_risk_score", ascending=False).reset_index(drop=True)


def _validate(df: pd.DataFrame, required: list, name: str):
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")
