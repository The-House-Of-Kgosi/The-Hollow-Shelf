"""tests/test_risk_score.py — The Hollow Shelf"""
import sys, os, pytest
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import risk_score


def make_products():
    return pd.DataFrame([{
        "sku":          "SKU-00001",
        "category":     "Liquor",
        "unit_cost":    120.0,
        "unit_retail":  200.0,
        "is_high_risk": True,
    }]).set_index("sku")


def make_module(sku, col_name, score, wh="WH-JHB-001"):
    return pd.DataFrame([{"sku": sku, "warehouse_id": wh, col_name: score}])


class TestCompositeScore:
    def test_all_zero_gives_zero(self):
        grv = make_module("SKU-00001", "grv_risk_score",      0)
        mov = make_module("SKU-00001", "movement_risk_score",  0)
        cyc = make_module("SKU-00001", "cycle_risk_score",     0)
        r   = risk_score.run(grv, pd.DataFrame(), mov, cyc, make_products())
        assert r["sku"].iloc[0]["composite_risk_score"] == pytest.approx(0.0, abs=0.1)

    def test_all_hundred_gives_hundred(self):
        grv = make_module("SKU-00001", "grv_risk_score",      100)
        mov = make_module("SKU-00001", "movement_risk_score",  100)
        cyc = make_module("SKU-00001", "cycle_risk_score",     100)
        r   = risk_score.run(grv, pd.DataFrame(), mov, cyc, make_products())
        assert r["sku"].iloc[0]["composite_risk_score"] == pytest.approx(100.0, abs=0.1)

    def test_weights_sum_to_one(self):
        w = risk_score.DEFAULT_CONFIG["sku_weights"]
        assert sum(w.values()) == pytest.approx(1.0, abs=1e-6)

    def test_movement_weight_approx(self):
        # movement = 100, rest = 0 → composite ≈ 0.35 × 100 = 35
        grv = make_module("SKU-00001", "grv_risk_score",      0)
        mov = make_module("SKU-00001", "movement_risk_score",  100)
        cyc = make_module("SKU-00001", "cycle_risk_score",     0)
        r   = risk_score.run(grv, pd.DataFrame(), mov, cyc, make_products())
        composite = r["sku"].iloc[0]["composite_risk_score"]
        assert 30 < composite < 40

    def test_grv_weight_approx(self):
        # grv = 100, rest = 0 → composite ≈ 0.30 × 100 = 30
        grv = make_module("SKU-00001", "grv_risk_score",      100)
        mov = make_module("SKU-00001", "movement_risk_score",  0)
        cyc = make_module("SKU-00001", "cycle_risk_score",     0)
        r   = risk_score.run(grv, pd.DataFrame(), mov, cyc, make_products())
        composite = r["sku"].iloc[0]["composite_risk_score"]
        assert 25 < composite < 35

    def test_missing_module_defaults_to_zero(self):
        # None modules handled gracefully
        mov = make_module("SKU-00001", "movement_risk_score", 100)
        r   = risk_score.run(None, None, mov, None, make_products())
        composite = r["sku"].iloc[0]["composite_risk_score"]
        # Only movement contributes: 0.35 × 100 = 35
        assert 30 < composite < 40


class TestClassify:
    def test_low(self):
        assert risk_score._classify(10, risk_score.DEFAULT_CONFIG["thresholds"]) == "low"

    def test_medium(self):
        assert risk_score._classify(60, risk_score.DEFAULT_CONFIG["thresholds"]) == "medium"

    def test_high(self):
        assert risk_score._classify(75, risk_score.DEFAULT_CONFIG["thresholds"]) == "high"

    def test_critical(self):
        assert risk_score._classify(90, risk_score.DEFAULT_CONFIG["thresholds"]) == "critical"

    def test_boundary_medium(self):
        assert risk_score._classify(50, risk_score.DEFAULT_CONFIG["thresholds"]) == "medium"

    def test_boundary_high(self):
        assert risk_score._classify(72, risk_score.DEFAULT_CONFIG["thresholds"]) == "high"

    def test_boundary_critical(self):
        assert risk_score._classify(88, risk_score.DEFAULT_CONFIG["thresholds"]) == "critical"


class TestEvaluate:
    def test_perfect_sku_detection(self):
        grv = make_module("SKU-00001", "grv_risk_score",      100)
        mov = make_module("SKU-00001", "movement_risk_score",  100)
        cyc = make_module("SKU-00001", "cycle_risk_score",     100)
        scores = risk_score.run(grv, pd.DataFrame(), mov, cyc, make_products())
        gt     = {("product", "SKU-00001"): {"bay_to_face_shrinkage"}}
        m      = risk_score.evaluate(scores, gt, threshold=50)
        assert m["sku"]["precision"] == 1.0
        assert m["sku"]["recall"]    == 1.0
        assert m["sku"]["f1"]        == 1.0

    def test_missed_sku_reduces_recall(self):
        grv = make_module("SKU-00001", "grv_risk_score",      5)
        mov = make_module("SKU-00001", "movement_risk_score",  5)
        cyc = make_module("SKU-00001", "cycle_risk_score",     5)
        scores = risk_score.run(grv, pd.DataFrame(), mov, cyc, make_products())
        gt     = {("product", "SKU-00001"): {"phantom_grv"}}
        m      = risk_score.evaluate(scores, gt, threshold=80)
        assert m["sku"]["recall"] == 0.0
        assert m["sku"]["fn"]     == 1

    def test_false_positive_reduces_precision(self):
        # Two SKUs — only one is fraud, both get flagged
        products = pd.DataFrame([
            {"sku":"SKU-00001","category":"Liquor","unit_cost":120.0,
             "unit_retail":200.0,"is_high_risk":True},
            {"sku":"SKU-00002","category":"Grocery","unit_cost":20.0,
             "unit_retail":35.0,"is_high_risk":False},
        ]).set_index("sku")
        grv = pd.DataFrame([
            {"sku":"SKU-00001","warehouse_id":"WH-JHB-001","grv_risk_score":100},
            {"sku":"SKU-00002","warehouse_id":"WH-JHB-001","grv_risk_score":100},
        ])
        mov = pd.DataFrame([
            {"sku":"SKU-00001","warehouse_id":"WH-JHB-001","movement_risk_score":100},
            {"sku":"SKU-00002","warehouse_id":"WH-JHB-001","movement_risk_score":100},
        ])
        cyc = pd.DataFrame([
            {"sku":"SKU-00001","warehouse_id":"WH-JHB-001","cycle_risk_score":100},
            {"sku":"SKU-00002","warehouse_id":"WH-JHB-001","cycle_risk_score":100},
        ])
        scores = risk_score.run(grv, pd.DataFrame(), mov, cyc, products)
        gt     = {("product", "SKU-00001"): {"phantom_grv"}}
        m      = risk_score.evaluate(scores, gt, threshold=50)
        assert m["sku"]["precision"]      < 1.0
        assert m["sku"]["fp"] == 1

    def test_empty_ground_truth(self):
        grv = make_module("SKU-00001", "grv_risk_score", 80)
        mov = make_module("SKU-00001", "movement_risk_score", 80)
        cyc = make_module("SKU-00001", "cycle_risk_score", 80)
        scores = risk_score.run(grv, pd.DataFrame(), mov, cyc, make_products())
        assert risk_score.evaluate(scores, {}) == {}


class TestSummary:
    def test_summary_counts_tiers(self):
        grv = make_module("SKU-00001", "grv_risk_score",      100)
        mov = make_module("SKU-00001", "movement_risk_score",  100)
        cyc = make_module("SKU-00001", "cycle_risk_score",     100)
        scores = risk_score.run(grv, pd.DataFrame(), mov, cyc, make_products())
        s = risk_score.summary(scores)
        assert s["total_skus"] == 1
        assert s["top_sku"]    == "SKU-00001"
        assert s["sku_tiers"]["critical"] + s["sku_tiers"]["high"] \
             + s["sku_tiers"]["medium"]   + s["sku_tiers"]["low"] == 1

    def test_summary_handles_empty(self):
        s = risk_score.summary({"sku": pd.DataFrame(), "supplier": pd.DataFrame()})
        assert s["total_skus"]      == 0
        assert s["total_suppliers"] == 0
        assert s["top_sku"]     is None
        assert s["top_supplier"] is None
