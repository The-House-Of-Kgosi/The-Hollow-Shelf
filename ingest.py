"""
src/ingest.py — The Hollow Shelf
Loads and validates all raw CSV inputs.

Fixes applied:
  - logging instead of bare print()
  - Required-column validation with clear ValueError
  - Warnings on date coercion failures
  - Configurable DATA_DIR via HOLLOW_SHELF_DATA_DIR environment variable
"""

import logging
import os
import sys

import pandas as pd

logger = logging.getLogger(__name__)

DATA_DIR = os.environ.get("HOLLOW_SHELF_DATA_DIR", "data/raw")

REQUIRED_COLS = {
    "products":   ["sku", "unit_cost", "unit_retail", "is_high_risk"],
    "pos":        ["po_id", "warehouse_id", "supplier_id", "sku", "quantity", "unit_cost", "total_value"],
    "grvs":       ["grv_id", "po_id", "warehouse_id", "sku", "received_date",
                   "received_hour", "grv_quantity", "po_quantity", "receiving_clerk"],
    "invoices":   ["invoice_id", "po_id", "supplier_id", "sku",
                   "invoice_total", "po_total", "unit_cost", "invoice_qty"],
    "movements":  ["movement_id", "warehouse_id", "sku", "movement_date",
                   "movement_type", "quantity", "authorised"],
    "counts":     ["count_id", "warehouse_id", "sku", "count_date",
                   "system_quantity", "physical_quantity", "variance"],
}


def load_products(path=None) -> pd.DataFrame:
    path = path or os.path.join(DATA_DIR, "products.csv")
    _chk(path)
    df = pd.read_csv(path, dtype=str)
    _validate(df, REQUIRED_COLS["products"], path)
    df["unit_cost"]    = pd.to_numeric(df["unit_cost"],    errors="coerce")
    df["unit_retail"]  = pd.to_numeric(df["unit_retail"],  errors="coerce")
    df["is_high_risk"] = df["is_high_risk"].map({"True": True, "False": False}).fillna(False)
    before = len(df)
    df = df.dropna(subset=["sku", "unit_cost"])
    _log_drop(before, len(df), "products")
    return df.set_index("sku")


def load_pos(path=None) -> pd.DataFrame:
    path = path or os.path.join(DATA_DIR, "purchase_orders.csv")
    _chk(path)
    df = pd.read_csv(path, dtype=str)
    _validate(df, REQUIRED_COLS["pos"], path)
    df["order_date"]  = _parse_dates(df, "order_date",  path)
    for col in ["quantity", "unit_cost", "total_value"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["po_id"])


def load_grvs(path=None) -> pd.DataFrame:
    path = path or os.path.join(DATA_DIR, "grv_records.csv")
    _chk(path)
    df = pd.read_csv(path, dtype=str)
    _validate(df, REQUIRED_COLS["grvs"], path)
    df["received_date"] = _parse_dates(df, "received_date", path)
    for col in ["grv_quantity", "po_quantity", "quantity_variance", "received_hour"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["grv_id"])


def load_invoices(path=None) -> pd.DataFrame:
    path = path or os.path.join(DATA_DIR, "supplier_invoices.csv")
    _chk(path)
    df = pd.read_csv(path, dtype=str)
    _validate(df, REQUIRED_COLS["invoices"], path)
    df["invoice_date"] = _parse_dates(df, "invoice_date", path)
    for col in ["invoice_qty", "unit_cost", "invoice_total", "po_total", "credit_note"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["invoice_id"])


def load_movements(path=None) -> pd.DataFrame:
    path = path or os.path.join(DATA_DIR, "inventory_movements.csv")
    _chk(path)
    df = pd.read_csv(path, dtype=str)
    _validate(df, REQUIRED_COLS["movements"], path)
    df["movement_date"] = _parse_dates(df, "movement_date", path)
    df["quantity"]      = pd.to_numeric(df["quantity"], errors="coerce")
    df["authorised"]    = df["authorised"].map({"True": True, "False": False}).fillna(True)
    return df.dropna(subset=["movement_id"])


def load_counts(path=None) -> pd.DataFrame:
    path = path or os.path.join(DATA_DIR, "cycle_counts.csv")
    _chk(path)
    df = pd.read_csv(path, dtype=str)
    _validate(df, REQUIRED_COLS["counts"], path)
    df["count_date"] = _parse_dates(df, "count_date", path)
    for col in ["system_quantity", "physical_quantity", "variance"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["count_id"])


def load_ground_truth(path=None) -> dict:
    path = path or os.path.join(DATA_DIR, "fraud_ground_truth.csv")
    if not os.path.exists(path):
        logger.warning("Ground truth file not found: %s", path)
        return {}
    df = pd.read_csv(path)
    return {
        (row["entity_type"], row["entity_id"]): set(row["fraud_types"].split("|"))
        for _, row in df.iterrows()
    }


def load_all(raw_dir=None) -> dict:
    raw_dir = raw_dir or DATA_DIR
    return {
        "products":  load_products( os.path.join(raw_dir, "products.csv")),
        "pos":       load_pos(      os.path.join(raw_dir, "purchase_orders.csv")),
        "grvs":      load_grvs(     os.path.join(raw_dir, "grv_records.csv")),
        "invoices":  load_invoices( os.path.join(raw_dir, "supplier_invoices.csv")),
        "movements": load_movements(os.path.join(raw_dir, "inventory_movements.csv")),
        "counts":    load_counts(   os.path.join(raw_dir, "cycle_counts.csv")),
    }


def _chk(path):
    if not os.path.exists(path):
        logger.error("File not found: %s — run simulate_data.py first.", path)
        sys.exit(1)


def _validate(df: pd.DataFrame, required: list, path: str):
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"{path} is missing required columns: {missing}\n"
            f"Found: {list(df.columns)}"
        )


def _parse_dates(df: pd.DataFrame, col: str, path: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series([pd.NaT] * len(df))
    parsed = pd.to_datetime(df[col], errors="coerce")
    n_bad  = parsed.isna().sum() - df[col].isna().sum()
    if n_bad > 0:
        logger.warning("%s: %d values in '%s' could not be parsed → NaT", path, n_bad, col)
    return parsed


def _log_drop(before: int, after: int, label: str):
    dropped = before - after
    if dropped:
        logger.warning("Dropped %d invalid rows from %s", dropped, label)
