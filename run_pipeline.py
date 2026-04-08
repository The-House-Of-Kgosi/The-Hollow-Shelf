"""
run_pipeline.py — The Hollow Shelf
End-to-end warehouse fraud detection pipeline.

Fixes applied:
  - logging throughout instead of bare print()
  - try/except around each engine — partial results preserved on failure
  - HOLLOW_SHELF_DATA_DIR environment variable support

Usage:
    python run_pipeline.py
    python run_pipeline.py --no-dashboard
    python run_pipeline.py --eval-threshold 40
    HOLLOW_SHELF_DATA_DIR=/mnt/data/raw python run_pipeline.py
"""

import argparse
import json
import logging
import os
import sys
import time

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

CONFIG = {
    "grv": {
        "short_receipt_pct":     0.10,
        "after_hours_start":     18,
        "clerk_z_threshold":     2.0,
        "duplicate_window_days": 1,
    },
    "supplier": {
        "invoice_uplift_threshold": 0.05,
        "round_number_pct":         0.35,
        "credit_note_z":            2.0,
    },
    "movement": {
        "unauth_min_count":      2,
        "consecutive_loss_days": 3,
        "shift_chi_p":           0.05,
    },
    "cycle": {
        "zero_variance_min_counts": 3,
        "perfect_match_threshold":  0.02,
    },
    "risk": {
        "sku_weights":  {"grv": 0.30, "movement": 0.35, "cycle": 0.35},
        "thresholds":   {"low": 25, "medium": 50, "high": 72, "critical": 88},
    },
}


def run(build_dashboard=True, eval_threshold=40.0):
    t0 = time.time()
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
    import ingest
    import grv_engine
    import supplier_engine
    import movement_engine
    import cycle_engine
    import risk_score

    _banner("THE HOLLOW SHELF — Detection Pipeline")

    logger.info("Loading data...")
    try:
        data = ingest.load_all()
    except SystemExit:
        logger.error("Data load failed. Run simulate_data.py first.")
        return

    products  = data["products"]
    pos       = data["pos"]
    grvs      = data["grvs"]
    invoices  = data["invoices"]
    movements = data["movements"]
    counts    = data["counts"]
    logger.info("Products:%d  POs:%d  GRVs:%d  Invoices:%d  Movements:%d  Counts:%d",
                len(products), len(pos), len(grvs), len(invoices), len(movements), len(counts))

    grv_res = _run_engine(
        "GRV integrity engine",
        lambda: grv_engine.run(grvs, pos, config=CONFIG["grv"]),
        "data/processed/grv_flags.csv",
    )

    sup_res = _run_engine(
        "Supplier collusion engine",
        lambda: supplier_engine.run(invoices, pos, config=CONFIG["supplier"]),
        "data/processed/supplier_flags.csv",
    )

    mov_res = _run_engine(
        "Inventory movement engine",
        lambda: movement_engine.run(movements, products, config=CONFIG["movement"]),
        "data/processed/movement_flags.csv",
    )

    cyc_res = _run_engine(
        "Cycle count integrity engine",
        lambda: cycle_engine.run(counts, products, config=CONFIG["cycle"]),
        "data/processed/cycle_flags.csv",
    )

    logger.info("Computing composite risk scores...")
    try:
        scores = risk_score.run(grv_res, sup_res, mov_res, cyc_res,
                                products, config=CONFIG["risk"])
        _save(scores["sku"],       "data/processed/risk_scores_sku.csv")
        _save(scores["supplier"],  "data/processed/risk_scores_supplier.csv")
    except Exception as exc:
        logger.exception("Risk scoring failed: %s", exc)
        return

    s = risk_score.summary(scores)
    logger.info("─── Summary ─────────────────────────────────────")
    logger.info("  SKUs scored:      %d", s["total_skus"])
    logger.info("  Suppliers scored: %d", s["total_suppliers"])
    logger.info("  SKU critical:     %d", s["sku_tiers"]["critical"])
    logger.info("  SKU high:         %d", s["sku_tiers"]["high"])
    logger.info("  Top risk SKU:     %s", s["top_sku"])
    logger.info("  Top supplier:     %s", s["top_supplier"])

    gt = ingest.load_ground_truth()
    if gt:
        logger.info("Evaluating against ground truth (threshold=%.0f)...", eval_threshold)
        metrics = risk_score.evaluate(scores, gt, threshold=eval_threshold)
        for entity, m in metrics.items():
            logger.info("  [%s] P:%.3f  R:%.3f  F1:%.3f  TP:%d FP:%d FN:%d",
                        entity.upper(), m["precision"], m["recall"], m["f1"],
                        m["tp"], m["fp"], m["fn"])

    if build_dashboard:
        logger.info("Building dashboard...")
        try:
            _build_dashboard(scores, s)
            logger.info("  dashboard/index.html")
        except Exception as exc:
            logger.exception("Dashboard build failed: %s", exc)

    logger.info("Pipeline complete in %.1fs", time.time() - t0)


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------

def _build_dashboard(scores, s):
    os.makedirs("dashboard", exist_ok=True)

    sku_df = scores.get("sku",     None)
    sup_df = scores.get("supplier",None)

    sku_tiers   = s.get("sku_tiers", {})
    tier_counts = [sku_tiers.get("critical",0), sku_tiers.get("high",0),
                   sku_tiers.get("medium",0),   sku_tiers.get("low",0)]

    buckets       = [f"{i}–{i+10}" for i in range(0, 100, 10)]
    bucket_counts = (
        [int(((sku_df["composite_risk_score"] >= i) &
              (sku_df["composite_risk_score"] < i+10)).sum())
         for i in range(0, 100, 10)]
        if sku_df is not None and not sku_df.empty else [0] * 10
    )

    cat_labels, cat_scores = [], []
    if sku_df is not None and not sku_df.empty and "category" in sku_df.columns:
        cat_avg = (sku_df.groupby("category")["composite_risk_score"]
                   .mean().sort_values(ascending=False).head(6))
        cat_labels = cat_avg.index.tolist()
        cat_scores = [round(v, 1) for v in cat_avg.values.tolist()]

    CMAP = {"critical":"#e05252","high":"#d4933a","medium":"#4a9fd4","low":"#3aad6e"}

    sku_rows = ""
    if sku_df is not None and not sku_df.empty:
        for _, r in sku_df.head(20).iterrows():
            tc = f"tier-{r.get('risk_tier','low')}"
            sku_rows += f"""<tr>
              <td class="rank">#{int(r.get('rank',0))}</td>
              <td class="mono">{r['sku']}</td>
              <td>{r.get('category','')}</td>
              <td>R {r.get('unit_cost',0):.2f}</td>
              <td>{'Yes' if r.get('is_high_risk') else 'No'}</td>
              <td>{r.get('w_grv_risk_score',0):.0f}</td>
              <td>{r.get('w_movement_risk_score',0):.0f}</td>
              <td>{r.get('w_cycle_risk_score',0):.0f}</td>
              <td><strong>{r.get('composite_risk_score',0):.0f}</strong></td>
              <td><span class="tier-badge {tc}">{r.get('risk_tier','').upper()}</span></td>
            </tr>"""

    sup_rows = ""
    if sup_df is not None and not sup_df.empty:
        for _, r in sup_df.head(15).iterrows():
            tc = f"tier-{r.get('risk_tier','low')}"
            sup_rows += f"""<tr>
              <td class="rank">#{int(r.get('rank',0))}</td>
              <td class="mono">{r.get('supplier_id','')}</td>
              <td>{int(r.get('total_invoices',0))}</td>
              <td>{'Yes' if r.get('flag_invoice_above_po') else 'No'}</td>
              <td>{'Yes' if r.get('flag_round_invoice') else 'No'}</td>
              <td>{'Yes' if r.get('flag_credit_note_cluster') else 'No'}</td>
              <td>{r.get('avg_uplift',0):.1%}</td>
              <td><strong>{r.get('composite_risk_score',0):.0f}</strong></td>
              <td><span class="tier-badge {tc}">{r.get('risk_tier','').upper()}</span></td>
            </tr>"""

    top_ids    = sku_df.head(10)["sku"].tolist()                  if sku_df is not None and not sku_df.empty else []
    top_scores = sku_df.head(10)["composite_risk_score"].tolist() if sku_df is not None and not sku_df.empty else []
    top_tiers  = sku_df.head(10)["risk_tier"].tolist()            if sku_df is not None and not sku_df.empty else []

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8">
<title>The Hollow Shelf — Warehouse Loss Intelligence</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.0/chart.umd.min.js"></script>
<style>
:root{{--bg:#07090d;--surface:#0e1520;--surface2:#141e2c;--border:#192638;
      --text:#ccdff0;--muted:#446080;--gold:#C9A84C;}}
*{{box-sizing:border-box;margin:0;padding:0;}}
body{{background:var(--bg);color:var(--text);font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;font-size:14px;}}
.hdr{{background:var(--surface);border-bottom:1px solid var(--border);padding:26px 34px;display:flex;justify-content:space-between;align-items:flex-start;}}
.hdr h1{{font-size:22px;font-weight:600;letter-spacing:-.02em;}} .hdr h1 span{{color:var(--gold);}}
.hdr p{{color:var(--muted);font-size:12px;margin-top:7px;max-width:540px;line-height:1.6;}}
.meta{{font-size:11px;color:var(--muted);text-align:right;line-height:2;}}
.wrap{{max-width:1400px;margin:0 auto;padding:26px 34px;}}
.lbl{{font-size:10px;font-weight:600;letter-spacing:.1em;color:var(--muted);text-transform:uppercase;margin-bottom:11px;}}
.grid6{{display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin-bottom:22px;}}
.met{{background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:14px 16px;}}
.mval{{font-size:24px;font-weight:600;margin-top:6px;}}
.red{{color:#e05252;}} .amb{{color:#d4933a;}} .blu{{color:#4a9fd4;}} .gld{{color:var(--gold);}}
.charts{{display:grid;grid-template-columns:1fr 1fr 1fr;gap:14px;margin-bottom:22px;}}
.card{{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:20px;}}
.tabs{{display:flex;gap:2px;margin-bottom:14px;}}
.tab{{padding:8px 18px;border-radius:6px;font-size:12px;font-weight:500;cursor:pointer;color:var(--muted);border:1px solid transparent;transition:all .15s;}}
.tab.active{{background:var(--surface2);border-color:var(--border);color:var(--text);}}
.tc{{display:none;}} .tc.active{{display:block;}}
table{{width:100%;border-collapse:collapse;font-size:12px;}}
th{{font-size:10px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);padding:8px 10px;text-align:left;border-bottom:1px solid var(--border);font-weight:500;white-space:nowrap;}}
td{{padding:9px 10px;border-bottom:1px solid rgba(25,38,56,.7);}}
tr:hover td{{background:rgba(255,255,255,.02);}}
.rank{{color:var(--muted);font-size:11px;}} .mono{{font-family:monospace;color:var(--gold);font-size:11px;}}
.tier-badge{{font-size:10px;font-weight:600;padding:2px 7px;border-radius:4px;}}
.tier-critical{{background:rgba(224,82,82,.18);color:#e05252;}}
.tier-high{{background:rgba(212,147,58,.18);color:#d4933a;}}
.tier-medium{{background:rgba(74,159,212,.18);color:#4a9fd4;}}
.tier-low{{background:rgba(58,173,110,.18);color:#3aad6e;}}
footer{{text-align:center;padding:24px;color:var(--muted);font-size:11px;border-top:1px solid var(--border);margin-top:8px;}}
</style></head><body>
<div class="hdr">
  <div><h1>The <span>Hollow Shelf</span></h1>
  <p>Warehouse stock flow fraud detection — phantom GRVs, supplier invoice inflation, bay-to-face shrinkage, and cycle count manipulation across the distribution network.</p></div>
  <div class="meta"><div>KM Mokoena · The House of Kgosi</div><div>github.com/The-House-Of-Kgosi</div><div>South Africa</div></div>
</div>
<div class="wrap">
  <div class="grid6">
    <div class="met"><div class="lbl">SKUs scored</div><div class="mval">{s['total_skus']}</div></div>
    <div class="met"><div class="lbl">Critical SKUs</div><div class="mval red">{s['sku_tiers']['critical']}</div></div>
    <div class="met"><div class="lbl">High risk SKUs</div><div class="mval amb">{s['sku_tiers']['high']}</div></div>
    <div class="met"><div class="lbl">Suppliers scored</div><div class="mval blu">{s['total_suppliers']}</div></div>
    <div class="met"><div class="lbl">Top risk SKU</div><div class="mval gld" style="font-size:14px;margin-top:9px">{s['top_sku'] or '—'}</div></div>
    <div class="met"><div class="lbl">Top supplier</div><div class="mval gld" style="font-size:14px;margin-top:9px">{s['top_supplier'] or '—'}</div></div>
  </div>
  <div class="charts">
    <div class="card"><div class="lbl">SKU risk tiers</div><canvas id="tc" height="190"></canvas></div>
    <div class="card"><div class="lbl">Score distribution</div><canvas id="dc" height="190"></canvas></div>
    <div class="card"><div class="lbl">Risk by category</div><canvas id="cc" height="190"></canvas></div>
  </div>
  <div class="tabs">
    <div class="tab active" onclick="sw('sku')">SKU Leaderboard</div>
    <div class="tab" onclick="sw('sup')">Supplier Risk</div>
  </div>
  <div id="tab-sku" class="tc active">
    <div class="card"><div class="lbl" style="margin-bottom:14px">Top 20 high-risk SKUs</div>
    <div style="overflow-x:auto"><table>
      <thead><tr><th>Rank</th><th>SKU</th><th>Category</th><th>Unit Cost</th><th>High Risk</th>
      <th>GRV</th><th>Movement</th><th>Cycle</th><th>Composite</th><th>Tier</th></tr></thead>
      <tbody>{sku_rows}</tbody>
    </table></div></div>
  </div>
  <div id="tab-sup" class="tc">
    <div class="card"><div class="lbl" style="margin-bottom:14px">Top 15 flagged suppliers</div>
    <div style="overflow-x:auto"><table>
      <thead><tr><th>Rank</th><th>Supplier ID</th><th>Invoices</th><th>Above PO</th>
      <th>Round Number</th><th>Credit Notes</th><th>Avg Uplift</th><th>Composite</th><th>Tier</th></tr></thead>
      <tbody>{sup_rows}</tbody>
    </table></div></div>
  </div>
</div>
<footer>The Hollow Shelf · KM Mokoena · github.com/The-House-Of-Kgosi · MIT</footer>
<script>
function sw(n){{document.querySelectorAll('.tab').forEach((t,i)=>t.classList.toggle('active',['sku','sup'][i]===n));document.querySelectorAll('.tc').forEach(t=>t.classList.remove('active'));document.getElementById('tab-'+n).classList.add('active');}}
new Chart(document.getElementById('tc'),{{type:'doughnut',data:{{labels:['Critical','High','Medium','Low'],datasets:[{{data:{json.dumps(tier_counts)},backgroundColor:['#e05252','#d4933a','#4a9fd4','#3aad6e'],borderWidth:0}}]}},options:{{plugins:{{legend:{{labels:{{color:'#446080',font:{{size:11}}}}}}}},cutout:'62%'}}}});
new Chart(document.getElementById('dc'),{{type:'bar',data:{{labels:{json.dumps(buckets)},datasets:[{{data:{json.dumps(bucket_counts)},backgroundColor:'#C9A84C',borderRadius:4}}]}},options:{{plugins:{{legend:{{display:false}}}},scales:{{x:{{ticks:{{color:'#446080',font:{{size:10}}}},grid:{{color:'#192638'}}}},y:{{ticks:{{color:'#446080'}},grid:{{color:'#192638'}}}}}}}}}});
new Chart(document.getElementById('cc'),{{type:'bar',data:{{labels:{json.dumps(cat_labels)},datasets:[{{data:{json.dumps(cat_scores)},backgroundColor:'#d4933a',borderRadius:4}}]}},options:{{indexAxis:'y',plugins:{{legend:{{display:false}}}},scales:{{x:{{ticks:{{color:'#446080'}},grid:{{color:'#192638'}},max:100}},y:{{ticks:{{color:'#446080',font:{{size:11}}}},grid:{{display:false}}}}}}}}}});
</script></body></html>"""

    with open("dashboard/index.html", "w", encoding="utf-8") as f:
        f.write(html)


def _run_engine(name, fn, save_path):
    logger.info("Running %s...", name)
    try:
        result = fn()
        _save(result, save_path)
        return result
    except Exception as exc:
        logger.exception("%s failed: %s — continuing with empty result", name, exc)
        return None


def _banner(t):
    logger.info("=" * 60)
    logger.info("  %s", t)
    logger.info("=" * 60)


def _save(df, path):
    if df is None or (hasattr(df, "empty") and df.empty):
        logger.warning("No data to save: %s", path)
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("  Saved: %s (%d rows)", path, len(df))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-dashboard",   action="store_true")
    parser.add_argument("--eval-threshold", type=float, default=40.0)
    args = parser.parse_args()
    run(build_dashboard=not args.no_dashboard, eval_threshold=args.eval_threshold)
