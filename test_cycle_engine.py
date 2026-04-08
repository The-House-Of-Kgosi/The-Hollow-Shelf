"""tests/test_cycle_engine.py — The Hollow Shelf"""
import sys, os, pytest
import pandas as pd
from datetime import datetime, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import cycle_engine

CFG = {
    "zero_variance_min_counts":  3,
    "perfect_match_threshold":   0.02,
}


def make_products(sku="SKU-00001", high_risk=True):
    return pd.DataFrame([{
        "sku":          sku,
        "category":     "Liquor",
        "unit_cost":    150.0,
        "unit_retail":  250.0,
        "is_high_risk": high_risk,
    }]).set_index("sku")


def make_counts(variances, sku="SKU-00001", wh="WH-JHB-001", counter_id="CNT-001"):
    rows = []
    base = datetime(2024, 1, 1)
    for i, v in enumerate(variances):
        sys_qty = 100
        rows.append({
            "count_id":          f"CNT-{i+1:08d}",
            "warehouse_id":      wh,
            "sku":               sku,
            "count_date":        (base + timedelta(days=i * 14)),
            "system_quantity":   sys_qty,
            "physical_quantity": max(0, sys_qty + v),
            "variance":          v,
            "counter_id":        counter_id,
        })
    return pd.DataFrame(rows)


class TestZeroVariance:
    def test_three_zero_variances_on_high_risk_flagged(self):
        df = make_counts([0, 0, 0])
        r  = cycle_engine.run(df, make_products(high_risk=True), config=CFG)
        row = r[(r["warehouse_id"] == "WH-JHB-001") & (r["sku"] == "SKU-00001")]
        assert row["flag_zero_variance"].values[0] == True

    def test_two_zero_variances_below_threshold_not_flagged(self):
        # Only 2 zeros — below min_counts=3
        df = make_counts([0, 0, -2])
        r  = cycle_engine.run(df, make_products(high_risk=True), config=CFG)
        row = r[(r["warehouse_id"] == "WH-JHB-001") & (r["sku"] == "SKU-00001")]
        assert row["flag_zero_variance"].values[0] == False

    def test_zero_variance_on_low_risk_sku_not_flagged(self):
        # Same pattern but low-risk SKU — not flagged
        df = make_counts([0, 0, 0])
        r  = cycle_engine.run(df, make_products(high_risk=False), config=CFG)
        row = r[(r["warehouse_id"] == "WH-JHB-001") & (r["sku"] == "SKU-00001")]
        assert row["flag_zero_variance"].values[0] == False

    def test_normal_variance_not_flagged(self):
        df = make_counts([-3, -1, -4, -2, -5])
        r  = cycle_engine.run(df, make_products(high_risk=True), config=CFG)
        row = r[(r["warehouse_id"] == "WH-JHB-001") & (r["sku"] == "SKU-00001")]
        assert row["flag_zero_variance"].values[0] == False


class TestPerfectMatchRate:
    def test_all_zeros_triggers_perfect_match(self):
        # 5/5 = 100% perfect match → rate > (1 - 0.02) = 0.98 → flag
        df = make_counts([0, 0, 0, 0, 0])
        r  = cycle_engine.run(df, make_products(high_risk=True), config=CFG)
        row = r[(r["warehouse_id"] == "WH-JHB-001") & (r["sku"] == "SKU-00001")]
        assert row["flag_perfect_match_rate"].values[0] == True

    def test_mostly_nonzero_not_flagged(self):
        # 1/5 = 20% match rate — not suspicious
        df = make_counts([0, -2, -3, -1, -4])
        r  = cycle_engine.run(df, make_products(high_risk=True), config=CFG)
        row = r[(r["warehouse_id"] == "WH-JHB-001") & (r["sku"] == "SKU-00001")]
        assert row["flag_perfect_match_rate"].values[0] == False


class TestPerfectMatchRateCalculation:
    def test_perfect_match_rate_is_proportion_of_zeros(self):
        # 3 zeros out of 5 counts = 0.6
        df = make_counts([0, 0, 0, -2, -3])
        r  = cycle_engine.run(df, make_products(high_risk=True), config=CFG)
        row = r[(r["warehouse_id"] == "WH-JHB-001") & (r["sku"] == "SKU-00001")]
        assert row["perfect_match_rate"].values[0] == pytest.approx(0.6, abs=0.01)


class TestCounterAnomaly:
    def test_counter_with_zero_std_flagged(self):
        # Counter CNT-001 always records variance=0 (std=0 → bottom 10%)
        # Counter CNT-002 has normal variance
        rows_c1 = make_counts([0, 0, 0, 0, 0], counter_id="CNT-001")
        rows_c2 = make_counts([-3, -5, -1, -4, -2],
                               sku="SKU-00002", counter_id="CNT-002")
        # Need a second product too
        products = pd.DataFrame([
            {"sku":"SKU-00001","category":"Liquor","unit_cost":150.0,
             "unit_retail":250.0,"is_high_risk":True},
            {"sku":"SKU-00002","category":"Grocery","unit_cost":20.0,
             "unit_retail":35.0,"is_high_risk":False},
        ]).set_index("sku")
        df = pd.concat([rows_c1, rows_c2], ignore_index=True)
        r  = cycle_engine.run(df, products, config=CFG)
        row = r[(r["sku"] == "SKU-00001")]
        # CNT-001 is the suspect counter — flag_counter_anomaly should be True
        assert row["flag_counter_anomaly"].values[0] == True


class TestInputValidation:
    def test_missing_variance_column_raises(self):
        bad = pd.DataFrame([{
            "count_id":          "CNT-00000001",
            "warehouse_id":      "WH-JHB-001",
            "sku":               "SKU-00001",
            "count_date":        datetime(2024, 1, 1),
            "system_quantity":   100,
            "physical_quantity": 98,
            # variance missing
            "counter_id":        "CNT-001",
        }])
        with pytest.raises(ValueError, match="variance"):
            cycle_engine.run(bad, make_products())

    def test_missing_count_id_raises(self):
        bad = pd.DataFrame([{
            "warehouse_id":      "WH-JHB-001",
            "sku":               "SKU-00001",
            "count_date":        datetime(2024, 1, 1),
            "system_quantity":   100,
            "physical_quantity": 98,
            "variance":          -2,
            "counter_id":        "CNT-001",
        }])
        with pytest.raises(ValueError, match="count_id"):
            cycle_engine.run(bad, make_products())
