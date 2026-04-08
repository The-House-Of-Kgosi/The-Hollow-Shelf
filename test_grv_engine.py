"""tests/test_grv_engine.py — The Hollow Shelf"""
import sys, os, pytest
import pandas as pd
from datetime import datetime, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import grv_engine

CFG = {
    "short_receipt_pct": 0.10,
    "after_hours_start": 18,
    "clerk_z_threshold": 2.0,
    "duplicate_window_days": 1,
}


def make_grv(grv_qty, po_qty, hour=10, clerk="CLK-001",
             po_id="PO-00000001", wh="WH-JHB-001", sku="SKU-00001"):
    return pd.DataFrame([{
        "grv_id":           "GRV-00000001",
        "po_id":            po_id,
        "warehouse_id":     wh,
        "supplier_id":      "SUP-0001",
        "sku":              sku,
        "received_date":    datetime(2024, 3, 10),
        "received_hour":    hour,
        "grv_quantity":     grv_qty,
        "po_quantity":      po_qty,
        "quantity_variance":grv_qty - po_qty,
        "receiving_clerk":  clerk,
    }])


def make_po(po_id="PO-00000001", qty=100):
    return pd.DataFrame([{
        "po_id":        po_id,
        "warehouse_id": "WH-JHB-001",
        "supplier_id":  "SUP-0001",
        "sku":          "SKU-00001",
        "order_date":   datetime(2024, 3, 8),
        "quantity":     qty,
        "unit_cost":    50.0,
        "total_value":  qty * 50.0,
    }])


class TestShortReceipt:
    def test_full_receipt_not_flagged(self):
        r = grv_engine.run(make_grv(100, 100), make_po(qty=100), config=CFG)
        assert r.iloc[0]["flag_short_receipt"] == False

    def test_short_receipt_flagged(self):
        r = grv_engine.run(make_grv(80, 100), make_po(qty=100), config=CFG)
        assert r.iloc[0]["flag_short_receipt"] == True

    def test_slight_variance_within_tolerance_not_flagged(self):
        # 95/100 = 5% short — below 10% threshold
        r = grv_engine.run(make_grv(95, 100), make_po(qty=100), config=CFG)
        assert r.iloc[0]["flag_short_receipt"] == False

    def test_exactly_at_threshold_not_flagged(self):
        # 90/100 = 10% short — at threshold, not below it
        r = grv_engine.run(make_grv(90, 100), make_po(qty=100), config=CFG)
        assert r.iloc[0]["flag_short_receipt"] == False

    def test_just_below_threshold_flagged(self):
        # 89/100 = 11% short — just over threshold
        r = grv_engine.run(make_grv(89, 100), make_po(qty=100), config=CFG)
        assert r.iloc[0]["flag_short_receipt"] == True


class TestAfterHours:
    def test_business_hours_not_flagged(self):
        r = grv_engine.run(make_grv(100, 100, hour=10), make_po(), config=CFG)
        assert r.iloc[0]["flag_after_hours_grv"] == False

    def test_exactly_at_threshold_flagged(self):
        r = grv_engine.run(make_grv(100, 100, hour=18), make_po(), config=CFG)
        assert r.iloc[0]["flag_after_hours_grv"] == True

    def test_late_night_flagged(self):
        r = grv_engine.run(make_grv(100, 100, hour=22), make_po(), config=CFG)
        assert r.iloc[0]["flag_after_hours_grv"] == True


class TestOrphanGRV:
    def test_orphan_grv_flagged(self):
        grv = make_grv(100, 100, po_id="PO-GHOST-001")
        po  = make_po(po_id="PO-REAL-001")
        r   = grv_engine.run(grv, po, config=CFG)
        assert r.iloc[0]["flag_orphan_grv"] == True

    def test_valid_grv_not_flagged(self):
        r = grv_engine.run(
            make_grv(100, 100, po_id="PO-00000001"),
            make_po(po_id="PO-00000001"),
            config=CFG,
        )
        assert r.iloc[0]["flag_orphan_grv"] == False


class TestInputValidation:
    def test_missing_grv_quantity_raises(self):
        bad = pd.DataFrame([{"grv_id":"G1","po_id":"P1","warehouse_id":"W1",
                              "sku":"S1","received_date":datetime(2024,1,1),
                              "received_hour":10,"po_quantity":100,"receiving_clerk":"CLK-001"}])
        with pytest.raises(ValueError, match="grv_quantity"):
            grv_engine.run(bad, make_po())

    def test_missing_po_id_in_pos_raises(self):
        bad_po = pd.DataFrame([{"warehouse_id":"W1","quantity":100}])
        with pytest.raises(ValueError, match="po_id"):
            grv_engine.run(make_grv(100, 100), bad_po)
