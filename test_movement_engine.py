"""tests/test_movement_engine.py — The Hollow Shelf"""
import sys, os, pytest
import pandas as pd
from datetime import datetime, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import movement_engine

CFG = {
    "unauth_min_count":      2,
    "consecutive_loss_days": 3,
    "shift_chi_p":           0.05,
}


def make_products(sku="SKU-00001", high_risk=True):
    return pd.DataFrame([{
        "sku":          sku,
        "category":     "Liquor",
        "unit_cost":    120.0,
        "unit_retail":  200.0,
        "is_high_risk": high_risk,
    }]).set_index("sku")


def make_movement(movement_id, sku, date, movement_type, quantity,
                  authorised=True, wh="WH-JHB-001"):
    return {
        "movement_id":   movement_id,
        "warehouse_id":  wh,
        "sku":           sku,
        "movement_date": date,
        "movement_type": movement_type,
        "quantity":      quantity,
        "from_location": "RECEIVING-BAY",
        "to_location":   "PICK-FACE",
        "operator_id":   "OPR-001",
        "authorised":    authorised,
    }


class TestUnauthorisedTransfer:
    def test_two_unauth_transfers_flagged(self):
        rows = [
            make_movement("MOV-01", "SKU-00001", datetime(2024,3,1), "transfer", -5, False),
            make_movement("MOV-02", "SKU-00001", datetime(2024,3,2), "transfer", -3, False),
        ]
        df = pd.DataFrame(rows)
        r  = movement_engine.run(df, make_products(), config=CFG)
        row = r[(r["warehouse_id"]=="WH-JHB-001") & (r["sku"]=="SKU-00001")]
        assert row["flag_unauthorised_transfer"].values[0] == True

    def test_one_unauth_transfer_not_flagged(self):
        rows = [
            make_movement("MOV-01","SKU-00001",datetime(2024,3,1),"transfer",-5,False),
        ]
        df = pd.DataFrame(rows)
        r  = movement_engine.run(df, make_products(), config=CFG)
        row = r[(r["warehouse_id"]=="WH-JHB-001") & (r["sku"]=="SKU-00001")]
        assert row["flag_unauthorised_transfer"].values[0] == False

    def test_authorised_transfers_not_flagged(self):
        rows = [
            make_movement("MOV-01","SKU-00001",datetime(2024,3,1),"transfer",-5,True),
            make_movement("MOV-02","SKU-00001",datetime(2024,3,2),"transfer",-3,True),
            make_movement("MOV-03","SKU-00001",datetime(2024,3,3),"transfer",-2,True),
        ]
        df = pd.DataFrame(rows)
        r  = movement_engine.run(df, make_products(), config=CFG)
        row = r[(r["warehouse_id"]=="WH-JHB-001") & (r["sku"]=="SKU-00001")]
        assert row["flag_unauthorised_transfer"].values[0] == False


class TestConsecutiveLoss:
    def test_three_consecutive_days_flagged(self):
        rows = [
            make_movement(f"MOV-{i:02d}","SKU-00001",
                          datetime(2024,3,i+1),"pick",-5,True)
            for i in range(3)
        ]
        df = pd.DataFrame(rows)
        r  = movement_engine.run(df, make_products(), config=CFG)
        row = r[(r["warehouse_id"]=="WH-JHB-001") & (r["sku"]=="SKU-00001")]
        assert row["flag_consecutive_loss"].values[0] == True

    def test_gaps_between_losses_not_flagged(self):
        rows = [
            make_movement("MOV-01","SKU-00001",datetime(2024,3,1),"pick",-5,True),
            make_movement("MOV-02","SKU-00001",datetime(2024,3,5),"pick",-5,True),
            make_movement("MOV-03","SKU-00001",datetime(2024,3,10),"pick",-5,True),
        ]
        df = pd.DataFrame(rows)
        r  = movement_engine.run(df, make_products(), config=CFG)
        row = r[(r["warehouse_id"]=="WH-JHB-001") & (r["sku"]=="SKU-00001")]
        assert row["flag_consecutive_loss"].values[0] == False

    def test_two_consecutive_below_threshold(self):
        rows = [
            make_movement("MOV-01","SKU-00001",datetime(2024,3,1),"pick",-5,True),
            make_movement("MOV-02","SKU-00001",datetime(2024,3,2),"pick",-5,True),
        ]
        df = pd.DataFrame(rows)
        r  = movement_engine.run(df, make_products(),
                                  config={**CFG,"consecutive_loss_days":3})
        row = r[(r["warehouse_id"]=="WH-JHB-001") & (r["sku"]=="SKU-00001")]
        assert row["flag_consecutive_loss"].values[0] == False


class TestHighLossRate:
    def test_high_risk_sku_large_loss_flagged(self):
        rows = [
            make_movement(f"MOV-{i:02d}","SKU-00001",
                          datetime(2024,3,1),"pick",-10,True)
            for i in range(6)   # 60 units lost > 50 threshold
        ]
        df = pd.DataFrame(rows)
        r  = movement_engine.run(df, make_products(high_risk=True), config=CFG)
        row = r[(r["warehouse_id"]=="WH-JHB-001") & (r["sku"]=="SKU-00001")]
        assert row["flag_high_loss_rate"].values[0] == True

    def test_low_risk_sku_not_flagged(self):
        rows = [
            make_movement(f"MOV-{i:02d}","SKU-00001",
                          datetime(2024,3,1),"pick",-10,True)
            for i in range(6)
        ]
        df = pd.DataFrame(rows)
        r  = movement_engine.run(df, make_products(high_risk=False), config=CFG)
        row = r[(r["warehouse_id"]=="WH-JHB-001") & (r["sku"]=="SKU-00001")]
        assert row["flag_high_loss_rate"].values[0] == False


class TestInputValidation:
    def test_missing_authorised_column_raises(self):
        bad = pd.DataFrame([{
            "movement_id":"M1","warehouse_id":"W1","sku":"S1",
            "movement_date":datetime(2024,1,1),"movement_type":"pick","quantity":-5,
        }])
        with pytest.raises(ValueError, match="authorised"):
            movement_engine.run(bad, make_products())
