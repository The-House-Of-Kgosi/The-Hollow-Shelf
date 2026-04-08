"""tests/test_supplier_engine.py — The Hollow Shelf"""
import sys, os, pytest
import pandas as pd
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import supplier_engine

CFG = {
    "invoice_uplift_threshold": 0.05,
    "round_number_pct":         0.35,
    "credit_note_z":            2.0,
}


def make_invoice(invoice_total, po_total, unit_cost=50.0,
                 credit_note=0.0, supplier_id="SUP-0001"):
    return pd.DataFrame([{
        "invoice_id":    "INV-00000001",
        "po_id":         "PO-00000001",
        "supplier_id":   supplier_id,
        "sku":           "SKU-00001",
        "invoice_date":  datetime(2024, 3, 11),
        "invoice_qty":   100,
        "unit_cost":     unit_cost,
        "invoice_total": invoice_total,
        "po_total":      po_total,
        "credit_note":   credit_note,
        "approved_by":   "MGR-001",
    }])


def make_po():
    return pd.DataFrame([{
        "po_id":        "PO-00000001",
        "warehouse_id": "WH-JHB-001",
        "supplier_id":  "SUP-0001",
        "sku":          "SKU-00001",
        "order_date":   datetime(2024, 3, 8),
        "quantity":     100,
        "unit_cost":    50.0,
        "total_value":  5000.0,
    }])


class TestInvoiceAbovePO:
    def test_invoice_above_threshold_flagged(self):
        # 20% above PO — above 5% threshold
        r = supplier_engine.run(make_invoice(6000, 5000), make_po(), config=CFG)
        assert r.iloc[0]["flag_invoice_above_po"] == True

    def test_invoice_within_threshold_not_flagged(self):
        # 3% above PO — within 5% tolerance
        r = supplier_engine.run(make_invoice(5150, 5000), make_po(), config=CFG)
        assert r.iloc[0]["flag_invoice_above_po"] == False

    def test_invoice_equal_to_po_not_flagged(self):
        r = supplier_engine.run(make_invoice(5000, 5000), make_po(), config=CFG)
        assert r.iloc[0]["flag_invoice_above_po"] == False

    def test_invoice_below_po_not_flagged(self):
        # Supplier discounted — not fraud
        r = supplier_engine.run(make_invoice(4800, 5000), make_po(), config=CFG)
        assert r.iloc[0]["flag_invoice_above_po"] == False


class TestRoundNumber:
    def test_round_invoice_multiple_of_500_flagged(self):
        r = supplier_engine.run(make_invoice(25000, 24000), make_po(), config=CFG)
        assert r.iloc[0]["flag_round_invoice"] == True

    def test_round_invoice_multiple_of_1000_flagged(self):
        r = supplier_engine.run(make_invoice(30000, 28000), make_po(), config=CFG)
        assert r.iloc[0]["flag_round_invoice"] == True

    def test_irregular_invoice_not_flagged(self):
        r = supplier_engine.run(make_invoice(24387.50, 23000), make_po(), config=CFG)
        assert r.iloc[0]["flag_round_invoice"] == False


class TestUpliftCalculation:
    def test_uplift_ratio_10_percent(self):
        r = supplier_engine.run(make_invoice(5500, 5000), make_po(), config=CFG)
        assert r.iloc[0]["avg_uplift"] == pytest.approx(0.10, abs=0.01)

    def test_zero_uplift(self):
        r = supplier_engine.run(make_invoice(5000, 5000), make_po(), config=CFG)
        assert r.iloc[0]["avg_uplift"] == pytest.approx(0.0, abs=0.01)

    def test_negative_uplift_shows_as_negative(self):
        r = supplier_engine.run(make_invoice(4500, 5000), make_po(), config=CFG)
        assert r.iloc[0]["avg_uplift"] < 0


class TestInputValidation:
    def test_missing_invoice_total_raises(self):
        bad = pd.DataFrame([{"invoice_id":"I1","supplier_id":"S1","sku":"K1",
                              "po_total":5000,"unit_cost":50,"invoice_qty":100}])
        with pytest.raises(ValueError, match="invoice_total"):
            supplier_engine.run(bad, make_po())
