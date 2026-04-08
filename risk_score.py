"""
src/risk_score.py — The Hollow Shelf
Composite risk scoring across GRV, supplier, movement, and cycle modules.

Produces three ranked leaderboards: SKU, supplier, and warehouse.
"""

import logging

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = {
    "sku_weights": {
        "grv":      0.30,
        "movement": 0.35,
        "cycle":    0.35,
    },
    "thresholds": {
        "low":      25,
        "medium":   50,
        "high":     72,
        "critical": 88,
    },
}


def run(grv_df, supplier_df, movement_df, cycle_df,
        products_df, config=None):
    """
    Build SKU, supplier, and warehouse risk leaderboards.

    Any module DataFrame may be None or empty — the engine handles
    missing module outputs gracefully by defaulting that score to 0.

    Returns dict with keys: 'sku', 'supplier', 'warehouse'
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}

    sku_scores       = _build_sku_scores(grv_df, movement_df, cycle_df, products_df, cfg)
    supplier_scores  = _build_supplier_scores(supplier_df, cfg)
    warehouse_scores = _build_warehouse_scores(sku_scores)

    return {
        "sku":       sku_scores,
        "supplier":  supplier_scores,
        "warehouse": warehouse_scores,
    }


def evaluate(risk_dict, ground_truth, threshold=40.0):
    if not ground_truth:
        return {}

    results = {}

    sku_df = risk_dict.get("sku", pd.DataFrame())
    sku_gt = {k[1] for k, v in ground_truth.items() if k[0] == "product"}
    if not sku_df.empty and "sku" in sku_df.columns:
        flagged = set(sku_df.loc[sku_df["composite_risk_score"] >= threshold, "sku"])
        results["sku"] = _metrics(flagged, sku_gt, set(sku_df["sku"]))

    sup_df = risk_dict.get("supplier", pd.DataFrame())
    sup_gt = {k[1] for k, v in ground_truth.items() if k[0] == "supplier"}
    if not sup_df.empty and "supplier_id" in sup_df.columns:
        flagged = set(sup_df.loc[sup_df["composite_risk_score"] >= threshold, "supplier_id"])
        results["supplier"] = _metrics(flagged, sup_gt, set(sup_df["supplier_id"]))

    return results


def summary(risk_dict):
    sku_df = risk_dict.get("sku",     pd.DataFrame())
    sup_df = risk_dict.get("supplier",pd.DataFrame())
    wh_df  = risk_dict.get("warehouse",pd.DataFrame())

    def tiers(df, col="composite_risk_score"):
        if df.empty or col not in df.columns:
            return {"critical":0,"high":0,"medium":0,"low":0}
        t = DEFAULT_CONFIG["thresholds"]
        return {
            "critical": int((df[col] >= t["critical"]).sum()),
            "high":     int(((df[col] >= t["high"]) & (df[col] < t["critical"])).sum()),
            "medium":   int(((df[col] >= t["medium"]) & (df[col] < t["high"])).sum()),
            "low":      int((df[col] < t["medium"]).sum()),
        }

    return {
        "total_skus":       len(sku_df),
        "total_suppliers":  len(sup_df),
        "total_warehouses": len(wh_df),
        "sku_tiers":        tiers(sku_df),
        "supplier_tiers":   tiers(sup_df),
        "top_sku":          sku_df.iloc[0]["sku"]         if not sku_df.empty else None,
        "top_supplier":     sup_df.iloc[0]["supplier_id"] if not sup_df.empty else None,
    }


# ---------------------------------------------------------------------------
# Score builders
# ---------------------------------------------------------------------------

def _build_sku_scores(grv_df, movement_df, cycle_df, products_df, cfg):
    w = cfg["sku_weights"]

    frames = []
    for df, col, wt in [
        (grv_df,      "grv_risk_score",      w["grv"]),
        (movement_df, "movement_risk_score",  w["movement"]),
        (cycle_df,    "cycle_risk_score",     w["cycle"]),
    ]:
        if df is None or df.empty or col not in df.columns:
            logger.warning("Module output for '%s' is empty or missing — defaulting to 0", col)
            continue
        agg = df.groupby("sku")[col].mean().reset_index()
        agg[f"w_{col}"] = agg[col] * wt
        frames.append(agg[["sku", col, f"w_{col}"]])

    if not frames:
        return pd.DataFrame()

    result = frames[0]
    for f in frames[1:]:
        result = result.merge(f, on="sku", how="outer")

    result = result.fillna(0)
    wcols  = [c for c in result.columns if c.startswith("w_")]
    result["composite_risk_score"] = result[wcols].sum(axis=1).round(1).clip(0, 100)
    result["risk_tier"] = result["composite_risk_score"].apply(
        lambda s: _classify(s, cfg["thresholds"])
    )

    if products_df is not None and not products_df.empty:
        meta = [c for c in ["category","unit_cost","unit_retail","is_high_risk"]
                if c in products_df.columns]
        result = result.merge(products_df[meta].reset_index(), on="sku", how="left")

    result = result.sort_values("composite_risk_score", ascending=False).reset_index(drop=True)
    result.insert(0, "rank", range(1, len(result)+1))
    return result


def _build_supplier_scores(supplier_df, cfg):
    if supplier_df is None or supplier_df.empty:
        return pd.DataFrame()
    result = supplier_df.copy()
    result["composite_risk_score"] = result.get(
        "supplier_risk_score", pd.Series(0.0, index=result.index)
    ).clip(0, 100)
    result["risk_tier"] = result["composite_risk_score"].apply(
        lambda s: _classify(s, cfg["thresholds"])
    )
    result = result.sort_values("composite_risk_score", ascending=False).reset_index(drop=True)
    result.insert(0, "rank", range(1, len(result)+1))
    return result


def _build_warehouse_scores(sku_scores):
    if sku_scores is None or sku_scores.empty:
        return pd.DataFrame()
    return pd.DataFrame([{
        "warehouse_id":        "ALL",
        "avg_sku_risk":        round(sku_scores["composite_risk_score"].mean(), 1),
        "n_critical_skus":     int((sku_scores["risk_tier"] == "critical").sum()),
        "n_high_skus":         int((sku_scores["risk_tier"] == "high").sum()),
        "composite_risk_score":round(sku_scores["composite_risk_score"].mean(), 1),
    }])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _classify(score, thresholds):
    if score >= thresholds["critical"]: return "critical"
    if score >= thresholds["high"]:     return "high"
    if score >= thresholds["medium"]:   return "medium"
    return "low"


def _metrics(flagged, true_set, all_set):
    tp = len(flagged & true_set)
    fp = len(flagged - true_set)
    fn = len(true_set - flagged)
    tn = len(all_set - flagged - true_set)
    p  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {
        "precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }
