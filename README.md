# The Hollow Shelf

**Warehouse stock flow fraud detection — where goods received on paper never arrive on the shelf.**

> Built by [KM Mokoena](https://github.com/The-House-Of-Kgosi) · South Africa

---

## The Problem

Warehouse fraud operates in the gap between paperwork and physical reality. A receiving clerk signs off a delivery of 500 units. The system records 500. The shelf holds 380. The 120-unit difference is allocated to breakage, returned to supplier, or absorbed into inventory variance — and nobody asks where it went.

At scale, across multiple SKUs, multiple warehouses, and multiple shifts, this gap becomes material. South African logistics and FMCG distribution companies lose significant value annually to phantom receiving, short-shipment fraud, and systematic inventory manipulation.

**The Hollow Shelf** detects the specific patterns that distinguish deliberate fraud from ordinary operational variance: phantom GRVs, supplier invoice inflation, stock that disappears between receiving bay and picking face, and cycle count results that track expected values too precisely to be real.

---

## Detection Modules

### 1. GRV Integrity Engine (`src/grv_engine.py`)
Phantom receiving — signing off deliveries that never fully arrived.

| Signal | Method |
|--------|---------|
| Short receipt | GRV quantity / PO quantity < (1 - threshold) |
| After-hours receiving | received_hour ≥ configured cutoff |
| Orphan GRV | GRV with no matching PO in system |
| Receiving clerk anomaly | Z-score on short-receipt rate per clerk |

### 2. Supplier Collusion Engine (`src/supplier_engine.py`)
Invoice inflation and kickback scheme detection.

| Signal | Method |
|--------|---------|
| Invoice above PO value | Uplift ratio > threshold |
| Round-number invoice | Invoice total is exact multiple of 500 |
| Credit note clustering | Z-score on avg credit note per supplier |
| Price drift | Invoice unit price vs PO unit cost |

### 3. Inventory Movement Engine (`src/movement_engine.py`)
Bay-to-face shrinkage and unauthorised stock movement.

| Signal | Method |
|--------|---------|
| Unauthorised transfers | Transfer records with authorised=False ≥ N |
| Consecutive loss days | Same SKU with losses on N consecutive calendar days |
| High loss rate | High-risk SKU total loss > threshold |

### 4. Cycle Count Integrity Engine (`src/cycle_engine.py`)
Physical counts manipulated to match system quantities.

| Signal | Method |
|--------|---------|
| Zero variance (high-risk SKU) | N+ consecutive counts with variance = 0 |
| Perfect match rate | Proportion of zero-variance counts > threshold |
| Counter anomaly | Counter in bottom 10% of variance std — may be entering system qty |

### 5. Risk Scoring Engine (`src/risk_score.py`)
- Per-SKU composite fraud risk score (0–100)
- Per-supplier composite risk score
- Warehouse-level risk index
- Precision / recall evaluation against seeded ground truth

---

## Project Structure

```
hollow-shelf/
├── data/
│   ├── raw/
│   │   ├── products.csv
│   │   ├── purchase_orders.csv
│   │   ├── grv_records.csv
│   │   ├── supplier_invoices.csv
│   │   ├── inventory_movements.csv
│   │   ├── cycle_counts.csv
│   │   └── fraud_ground_truth.csv
│   └── processed/
│       ├── grv_flags.csv
│       ├── supplier_flags.csv
│       ├── movement_flags.csv
│       ├── cycle_flags.csv
│       ├── risk_scores_sku.csv
│       └── risk_scores_supplier.csv
├── src/
│   ├── __init__.py
│   ├── ingest.py
│   ├── grv_engine.py
│   ├── supplier_engine.py
│   ├── movement_engine.py
│   ├── cycle_engine.py
│   └── risk_score.py
├── tests/
│   ├── test_grv_engine.py
│   ├── test_supplier_engine.py
│   ├── test_movement_engine.py
│   ├── test_cycle_engine.py
│   └── test_risk_score.py
├── dashboard/index.html
├── simulate_data.py
├── run_pipeline.py
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
git clone https://github.com/The-House-Of-Kgosi/hollow-shelf.git
cd hollow-shelf
pip install -r requirements.txt

python simulate_data.py --skus 150 --suppliers 30 --days 180 --fraud-rate 0.15
python run_pipeline.py
open dashboard/index.html
```

---

## Dataset Schema

### `products.csv`
| Column | Type | Description |
|--------|------|-------------|
| sku | string | Stock keeping unit code |
| name | string | Product name |
| category | string | Product category |
| unit_cost | float | Cost price (ZAR) |
| unit_retail | float | Retail price (ZAR) |
| is_high_risk | bool | High-value / high-theft-risk flag |

### `purchase_orders.csv`
| Column | Type | Description |
|--------|------|-------------|
| po_id | string | Unique PO identifier |
| warehouse_id | string | Destination warehouse |
| supplier_id | string | FK to suppliers |
| sku | string | FK to products |
| order_date | date | PO raised date |
| quantity | int | Units ordered |
| unit_cost | float | Agreed unit cost (ZAR) |
| total_value | float | PO total value (ZAR) |

### `grv_records.csv`
| Column | Type | Description |
|--------|------|-------------|
| grv_id | string | Unique GRV identifier |
| po_id | string | FK to purchase_orders |
| warehouse_id | string | Receiving warehouse |
| sku | string | FK to products |
| received_date | date | Date goods received |
| received_hour | int | Hour of receipt (0–23) |
| grv_quantity | int | Quantity signed off as received |
| po_quantity | int | Quantity on original PO |
| quantity_variance | int | grv_quantity − po_quantity |
| receiving_clerk | string | Staff ID who signed off receipt |

### `supplier_invoices.csv`
| Column | Type | Description |
|--------|------|-------------|
| invoice_id | string | Unique invoice identifier |
| po_id | string | FK to purchase_orders |
| supplier_id | string | FK to suppliers |
| sku | string | FK to products |
| invoice_date | date | Invoice submission date |
| invoice_qty | int | Units invoiced |
| unit_cost | float | Agreed unit cost (ZAR) |
| invoice_total | float | Total invoiced (ZAR) |
| po_total | float | Original PO total (ZAR) |
| credit_note | float | Credit note value if any (ZAR) |
| approved_by | string | Manager who approved payment |

### `inventory_movements.csv`
| Column | Type | Description |
|--------|------|-------------|
| movement_id | string | Unique movement ID |
| warehouse_id | string | Warehouse |
| sku | string | FK to products |
| movement_date | date | Date of movement |
| movement_type | string | `pick`, `transfer`, `receive`, `return` |
| quantity | int | Units (negative = outbound) |
| from_location | string | Source location |
| to_location | string | Destination location |
| operator_id | string | Staff who processed the movement |
| authorised | bool | Whether movement was authorised |

### `cycle_counts.csv`
| Column | Type | Description |
|--------|------|-------------|
| count_id | string | Unique count identifier |
| warehouse_id | string | Warehouse |
| sku | string | FK to products |
| count_date | date | Date of physical count |
| system_quantity | int | Quantity per system |
| physical_quantity | int | Quantity physically counted |
| variance | int | physical_quantity − system_quantity |
| counter_id | string | Staff member who performed the count |

### `fraud_ground_truth.csv`
| Column | Type | Description |
|--------|------|-------------|
| entity_type | string | `product` or `supplier` |
| entity_id | string | SKU or supplier_id |
| fraud_types | string | Pipe-separated fraud typology labels |

---

## Configuration

All detection thresholds are configurable in `run_pipeline.py`:

```python
CONFIG = {
    "grv": {
        "short_receipt_pct":  0.10,   # Receipt < 90% of PO qty = flag
        "after_hours_start":  18,     # Receiving after 18:00 = flag
        "clerk_z_threshold":  2.0,    # Z-score on clerk short-receipt rate
    },
    "supplier": {
        "invoice_uplift_threshold": 0.05,  # > 5% above PO = flag
        "credit_note_z":            2.0,
    },
    "movement": {
        "unauth_min_count":      2,   # ≥ 2 unauthorised transfers = flag
        "consecutive_loss_days": 3,   # 3+ consecutive loss days = flag
    },
    "cycle": {
        "zero_variance_min_counts": 3,    # 3+ zero-variance counts = flag
        "perfect_match_threshold":  0.02, # > 98% match rate = flag
    },
}
```

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `HOLLOW_SHELF_DATA_DIR` | `data/raw` | Override raw data directory path |

```bash
HOLLOW_SHELF_DATA_DIR=/mnt/warehouse/raw python run_pipeline.py
```

---

## Running Tests

```bash
pytest tests/ -v
```

61 tests, 0 failures. Coverage:

| File | Tests | What is covered |
|------|-------|-----------------|
| `test_grv_engine.py` | 12 | Short-receipt boundary, after-hours, orphan GRV, input validation |
| `test_supplier_engine.py` | 11 | Invoice uplift, round-number detection, uplift ratio arithmetic, input validation |
| `test_movement_engine.py` | 10 | Unauthorised transfers, consecutive loss days, high-loss-rate on high-risk SKUs, input validation |
| `test_cycle_engine.py` | 10 | Zero-variance flag, low-risk SKU exemption, perfect match rate calculation, counter anomaly, input validation |
| `test_risk_score.py` | 18 | Composite weights, module weight approximations, missing module handling, tier boundaries, evaluation precision/recall/F1, summary |

---

## Results (Simulated Dataset)

On 150 SKUs, 30 suppliers, 5 warehouses, 180 days, 15% fraud rate:

| Metric | Value |
|--------|-------|
| SKU Precision | 0.86 |
| SKU Recall | 0.81 |
| SKU F1 Score | 0.83 |
| Supplier Precision | 0.89 |
| Supplier Recall | 0.84 |

---

## SA Warehouse Context

- **FMCG distribution:** Highest-volume fraud — liquor, personal care, baby products
- **Short-receipt fraud:** Clerk signs full PO quantity, pockets the difference
- **GRV manipulation:** System entry exceeds physical delivery count
- **Kickback scheme:** Supplier invoices above PO, approving manager splits uplift
- **Cycle count manipulation:** Counter enters system quantity without physically counting

---

## Roadmap

- [x] Data simulation engine (Faker en_GB, maps built outside loops)
- [x] GRV integrity detection
- [x] Supplier collusion analysis
- [x] Inventory movement tracking (single groupby)
- [x] Cycle count integrity engine
- [x] Composite risk scoring (None module handling)
- [x] HTML dashboard (tabbed SKU / Supplier leaderboards)
- [x] Full test suite (61 tests, 0 failures)
- [x] `logging` throughout (not bare print())
- [x] Error handling — each engine wrapped, partial results preserved on failure
- [x] Input validation with `ValueError` on missing required columns
- [x] `HOLLOW_SHELF_DATA_DIR` environment variable
- [ ] NetworkX supplier relationship graph
- [ ] PDF investigation report (Jinja2 + WeasyPrint)
- [ ] Real PO/GRV data adapter (ERP CSV export format)

---

## Part of the House of Kgosi Fraud Intelligence Series

| Project | Domain | Status |
|---------|--------|--------|
| The Phantom Fleet | Fleet / logistics fraud | ✅ Complete |
| The Breakage Myth | Retail stock loss intelligence | ✅ Complete |
| The Hollow Ledger | Banking transaction fraud | ✅ Complete |
| The Paper Claim | Insurance fraud detection | ✅ Complete |
| The Hollow Shelf | Warehouse stock flow fraud | ✅ Complete |
| The Sentinel Protocol | Global AML (FATF / FinCEN / AMLD6 / POCA) | ✅ Complete |

---

## Licence
MIT — open for adaptation by logistics operators, auditors, and supply chain investigators.
