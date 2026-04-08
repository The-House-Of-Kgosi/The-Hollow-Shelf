"""
simulate_data.py — The Hollow Shelf
Generates synthetic warehouse fraud data.

Fixes applied:
  - Faker locale changed from en_ZA (invalid) to en_GB
  - product_map / supplier lookup built once, outside all loops

Usage:
    python simulate_data.py --skus 150 --suppliers 30 --days 180 --fraud-rate 0.15
"""

import argparse
import csv
import os
import random
from datetime import datetime, timedelta

from faker import Faker

fake = Faker("en_GB")
random.seed(42)

CATEGORIES = {
    "Liquor":        {"price_range": (45,  850),  "high_risk": True},
    "Personal Care": {"price_range": (25,  600),  "high_risk": True},
    "Baby":          {"price_range": (55,  420),  "high_risk": True},
    "Grocery":       {"price_range": (8,   180),  "high_risk": False},
    "Electronics":   {"price_range": (120, 3500), "high_risk": True},
    "Household":     {"price_range": (15,  280),  "high_risk": False},
}

WAREHOUSES = ["WH-JHB-001","WH-JHB-002","WH-CPT-001","WH-DBN-001","WH-PTA-001"]

FRAUD_TYPES = [
    "phantom_grv",
    "supplier_invoice_inflation",
    "bay_to_face_shrinkage",
    "cycle_count_manipulation",
    "short_receipt",
]


def generate_products(n):
    cats = list(CATEGORIES.keys())
    products = []
    for i in range(n):
        cat  = random.choice(cats)
        cfg  = CATEGORIES[cat]
        cost = round(random.uniform(*cfg["price_range"]), 2)
        products.append({
            "sku":          f"SKU-{i+1:05d}",
            "name":         f"{fake.company()[:15]} {cat} {i+1}",
            "category":     cat,
            "unit_cost":    cost,
            "unit_retail":  round(cost * random.uniform(1.3, 1.8), 2),
            "is_high_risk": cfg["high_risk"],
        })
    return products


def generate_suppliers(n):
    return [
        {
            "supplier_id":   f"SUP-{i+1:04d}",
            "supplier_name": fake.company(),
            "category":      random.choice(list(CATEGORIES.keys())),
        }
        for i in range(n)
    ]


def assign_fraud(products, suppliers, fraud_rate):
    fraud_map = {}
    n_prod = int(len(products) * fraud_rate)
    n_sup  = int(len(suppliers) * fraud_rate)
    for p in random.sample(products, n_prod):
        fraud_map[("product", p["sku"])] = random.sample(FRAUD_TYPES, random.randint(1, 2))
    for s in random.sample(suppliers, n_sup):
        fraud_map[("supplier", s["supplier_id"])] = ["supplier_invoice_inflation"]
    return fraud_map


def generate_pos_grvs_invoices(products, suppliers, fraud_map, start_date, n_days):
    pos, grvs, invoices = [], [], []
    po_ctr = grv_ctr = inv_ctr = 1

    # Built once — not inside the loop
    supplier_list = suppliers

    for wh in WAREHOUSES:
        for day_offset in range(0, n_days, random.randint(3, 7)):
            order_date = start_date + timedelta(days=day_offset)
            for _ in range(random.randint(5, 15)):
                supplier  = random.choice(supplier_list)
                sid       = supplier["supplier_id"]
                product   = random.choice(products)
                sku       = product["sku"]
                fraud_p   = fraud_map.get(("product", sku), [])
                fraud_s   = fraud_map.get(("supplier", sid), [])

                po_qty    = random.randint(50, 500)
                unit_cost = product["unit_cost"]
                po_total  = round(po_qty * unit_cost, 2)
                po_id     = f"PO-{po_ctr:08d}"

                pos.append({
                    "po_id":        po_id,
                    "warehouse_id": wh,
                    "supplier_id":  sid,
                    "sku":          sku,
                    "order_date":   order_date.strftime("%Y-%m-%d"),
                    "quantity":     po_qty,
                    "unit_cost":    unit_cost,
                    "total_value":  po_total,
                })
                po_ctr += 1

                # GRV
                recv_date = order_date + timedelta(days=random.randint(1, 5))
                recv_qty  = po_qty
                if "short_receipt" in fraud_p:
                    recv_qty = int(po_qty * random.uniform(0.6, 0.85))
                hour = random.randint(6, 18)
                if "phantom_grv" in fraud_p and random.random() < 0.3:
                    hour = random.choice([20, 21, 22])
                clerk = (
                    f"CLK-{random.randint(1, 3):03d}"
                    if "short_receipt" in fraud_p
                    else f"CLK-{random.randint(1, 20):03d}"
                )
                grvs.append({
                    "grv_id":           f"GRV-{grv_ctr:08d}",
                    "po_id":            po_id,
                    "warehouse_id":     wh,
                    "supplier_id":      sid,
                    "sku":              sku,
                    "received_date":    recv_date.strftime("%Y-%m-%d"),
                    "received_hour":    hour,
                    "grv_quantity":     recv_qty,
                    "po_quantity":      po_qty,
                    "quantity_variance":recv_qty - po_qty,
                    "receiving_clerk":  clerk,
                })
                grv_ctr += 1

                # Invoice
                invoice_total = round(po_qty * unit_cost, 2)
                if "supplier_invoice_inflation" in fraud_s:
                    inflation     = random.uniform(1.08, 1.35)
                    invoice_total = round(invoice_total * inflation, 2)
                    if random.random() < 0.5:
                        invoice_total = round(invoice_total / 500) * 500

                credit_note = 0.0
                if random.random() < 0.05:
                    credit_note = round(invoice_total * random.uniform(0.05, 0.2), 2)
                if "supplier_invoice_inflation" in fraud_s and random.random() < 0.25:
                    credit_note = round(invoice_total * random.uniform(0.1, 0.3), 2)

                invoices.append({
                    "invoice_id":    f"INV-{inv_ctr:08d}",
                    "po_id":         po_id,
                    "supplier_id":   sid,
                    "sku":           sku,
                    "invoice_date":  (recv_date + timedelta(days=random.randint(0, 3))).strftime("%Y-%m-%d"),
                    "invoice_qty":   po_qty,
                    "unit_cost":     unit_cost,
                    "invoice_total": invoice_total,
                    "po_total":      po_total,
                    "credit_note":   credit_note,
                    "approved_by":   f"MGR-{random.randint(1, 8):03d}",
                })
                inv_ctr += 1

    return pos, grvs, invoices


def generate_movements(products, fraud_map, start_date, n_days):
    movements = []
    mov_ctr   = 1
    for wh in WAREHOUSES:
        for product in products:
            sku     = product["sku"]
            fraud_p = fraud_map.get(("product", sku), [])
            cur_date = start_date
            while cur_date < start_date + timedelta(days=n_days):
                picks = random.randint(1, 20)
                movements.append({
                    "movement_id":   f"MOV-{mov_ctr:09d}",
                    "warehouse_id":  wh,
                    "sku":           sku,
                    "movement_date": cur_date.strftime("%Y-%m-%d"),
                    "movement_type": "pick",
                    "quantity":      -picks,
                    "from_location": "PICK-FACE",
                    "to_location":   "DISPATCH",
                    "operator_id":   f"OPR-{random.randint(1, 30):03d}",
                    "authorised":    True,
                })
                mov_ctr += 1
                if "bay_to_face_shrinkage" in fraud_p and random.random() < 0.2:
                    lost = random.randint(2, 8)
                    movements.append({
                        "movement_id":   f"MOV-{mov_ctr:09d}",
                        "warehouse_id":  wh,
                        "sku":           sku,
                        "movement_date": cur_date.strftime("%Y-%m-%d"),
                        "movement_type": "transfer",
                        "quantity":      -lost,
                        "from_location": "RECEIVING-BAY",
                        "to_location":   "PICK-FACE",
                        "operator_id":   f"OPR-{random.randint(1, 5):03d}",
                        "authorised":    False,
                    })
                    mov_ctr += 1
                cur_date += timedelta(days=1)
    return movements


def generate_cycle_counts(products, fraud_map, start_date, n_days):
    counts      = []
    count_ctr   = 1
    count_dates = [start_date + timedelta(days=d) for d in range(0, n_days, 14)]
    for wh in WAREHOUSES:
        for product in random.sample(products, min(40, len(products))):
            sku     = product["sku"]
            fraud_p = fraud_map.get(("product", sku), [])
            for cdate in count_dates:
                sys_qty  = random.randint(50, 500)
                variance = (
                    0 if "cycle_count_manipulation" in fraud_p
                    else random.randint(-8, 2)
                )
                counts.append({
                    "count_id":          f"CNT-{count_ctr:08d}",
                    "warehouse_id":      wh,
                    "sku":               sku,
                    "count_date":        cdate.strftime("%Y-%m-%d"),
                    "system_quantity":   sys_qty,
                    "physical_quantity": max(0, sys_qty + variance),
                    "variance":          variance,
                    "counter_id":        f"CNT-{random.randint(1, 10):03d}",
                })
                count_ctr += 1
    return counts


def write_csv(path, rows, fieldnames):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"  Written: {path} ({len(rows)} rows)")


def main():
    parser = argparse.ArgumentParser(description="The Hollow Shelf — data simulator")
    parser.add_argument("--skus",       type=int,   default=150)
    parser.add_argument("--suppliers",  type=int,   default=30)
    parser.add_argument("--days",       type=int,   default=180)
    parser.add_argument("--fraud-rate", type=float, default=0.15)
    args = parser.parse_args()

    start = datetime(2024, 1, 1)
    print(f"\nThe Hollow Shelf — Data Simulator")
    print(f"SKUs:{args.skus} | Suppliers:{args.suppliers} | Days:{args.days} | Fraud:{args.fraud_rate:.0%}\n")

    products  = generate_products(args.skus)
    suppliers = generate_suppliers(args.suppliers)
    fraud_map = assign_fraud(products, suppliers, args.fraud_rate)
    print(f"  Fraud entities: {len(fraud_map)}")

    pos, grvs, invoices = generate_pos_grvs_invoices(
        products, suppliers, fraud_map, start, args.days
    )
    movements = generate_movements(products, fraud_map, start, args.days)
    counts    = generate_cycle_counts(products, fraud_map, start, args.days)

    write_csv("data/raw/products.csv",            products,  list(products[0].keys()))
    write_csv("data/raw/purchase_orders.csv",     pos,       list(pos[0].keys()))
    write_csv("data/raw/grv_records.csv",         grvs,      list(grvs[0].keys()))
    write_csv("data/raw/supplier_invoices.csv",   invoices,  list(invoices[0].keys()))
    write_csv("data/raw/inventory_movements.csv", movements, list(movements[0].keys()))
    write_csv("data/raw/cycle_counts.csv",        counts,    list(counts[0].keys()))

    truth = [
        {"entity_type": k[0], "entity_id": k[1], "fraud_types": "|".join(v)}
        for k, v in fraud_map.items()
    ]
    write_csv("data/raw/fraud_ground_truth.csv", truth,
              ["entity_type", "entity_id", "fraud_types"])

    print(f"\nDone. POs:{len(pos)} GRVs:{len(grvs)} Invoices:{len(invoices)} "
          f"Movements:{len(movements)} Counts:{len(counts)}")


if __name__ == "__main__":
    main()
