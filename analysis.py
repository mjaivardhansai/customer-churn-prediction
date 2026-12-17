#!/usr/bin/env python3
"""End-to-end churn analytics pipeline (Python standard library only).

⚠ SYNTHETIC DATA throughout: input is produced by ``generate_dataset.py``.

Pipeline: validate/clean raw CSV -> clean CSV + SQLite DB -> EDA ->
feature engineering -> stratified split -> logistic regression (gradient
descent) vs Gaussian naive Bayes (both from scratch, see ``models.py``) ->
risk segments + revenue at risk -> Markdown report, SVG charts,
summary JSON, data-quality report and interactive HTML dashboard.

Usage:  python3 analysis.py [--input data/customers_raw.csv] [--seed N]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from dashboard import render_dashboard
from models import (FeatureEncoder, GaussianNaiveBayes, LogisticRegressionGD,
                    classification_metrics, risk_segment, roc_curve,
                    stratified_split, threshold_sweep)

ROOT = Path(__file__).parent
SEED = 20261218

CONTRACT_MAP = {"month-to-month": "Month-to-month", "one year": "One year",
                "two year": "Two year"}
INTERNET_MAP = {"fiber optic": "Fiber optic", "dsl": "DSL",
                "no internet": "No internet"}
PAYMENT_MAP = {"electronic check": "Electronic check",
               "credit card": "Credit card", "bank transfer": "Bank transfer",
               "mailed check": "Mailed check"}
CHURN_MAP = {"yes": 1, "y": 1, "1": 1, "true": 1,
             "no": 0, "n": 0, "0": 0, "false": 0}
CLEAN_FIELDS = ["customer_id", "tenure_months", "contract_type",
                "monthly_charges", "total_charges", "internet_service",
                "phone_service", "streaming_tv", "tech_support",
                "payment_method", "support_tickets_6m",
                "avg_monthly_usage_gb", "paperless_billing", "churn"]


# ---------------------------------------------------------------- cleaning
def _num(value):
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def _yes_no(value) -> str:
    return "Yes" if str(value).strip().lower() in ("yes", "y", "1", "true") else "No"


def clean_rows(raw: list[dict]) -> tuple[list[dict], dict]:
    """Validate/clean raw rows; return (clean rows, quality audit dict).

    Policy (documented in report/DATA_QUALITY.md): duplicates and rows with
    an unusable label/tenure/charge are dropped; missing numerics are
    median-imputed; missing payment method becomes ``Unknown``; category
    casing/whitespace and churn-label variants are normalised.
    """
    checks: Counter = Counter()
    seen_ids: set[str] = set()

    def median_of(field):
        vals = [v for v in (_num(r.get(field)) for r in raw)
                if v is not None and 0 <= v <= 100000]
        return statistics.median(vals) if vals else 0.0

    med_monthly = median_of("monthly_charges")
    med_usage = median_of("avg_monthly_usage_gb")
    med_tickets = round(median_of("support_tickets_6m"))

    clean: list[dict] = []
    for row in raw:
        cid = str(row.get("customer_id", "")).strip()
        if not cid:
            checks["dropped_missing_customer_id"] += 1
            continue
        if cid in seen_ids:
            checks["dropped_duplicate_customer_id"] += 1
            continue
        churn_raw = str(row.get("churn", "")).strip().lower()
        if churn_raw not in CHURN_MAP:
            checks["dropped_invalid_churn_label"] += 1
            continue
        if churn_raw not in ("yes", "no"):
            checks["normalised_churn_label"] += 1
        tenure = _num(row.get("tenure_months"))
        if tenure is None or tenure < 0 or tenure > 120:
            checks["dropped_invalid_tenure"] += 1
            continue
        monthly = _num(row.get("monthly_charges"))
        if monthly is None:
            monthly = med_monthly
            checks["imputed_monthly_charges_median"] += 1
        elif monthly <= 0 or monthly > 200:
            checks["dropped_impossible_monthly_charges"] += 1
            continue
        contract_raw = str(row.get("contract_type", "")).strip()
        contract = CONTRACT_MAP.get(contract_raw.lower())
        if contract is None:
            checks["dropped_invalid_contract_type"] += 1
            continue
        if contract_raw != contract:
            checks["normalised_contract_type"] += 1
        internet = INTERNET_MAP.get(
            str(row.get("internet_service", "")).strip().lower())
        if internet is None:
            checks["dropped_invalid_internet_service"] += 1
            continue
        payment_raw = str(row.get("payment_method", "")).strip()
        payment = PAYMENT_MAP.get(payment_raw.lower())
        if payment is None:
            payment = "Unknown"
            checks["payment_method_set_unknown"] += 1
        total = _num(row.get("total_charges"))
        if total is None or total < 0:
            total = round(monthly * max(int(tenure), 1), 2)
            checks["imputed_total_charges_from_monthly_x_tenure"] += 1
        usage = _num(row.get("avg_monthly_usage_gb"))
        if usage is None or usage < 0:
            usage = med_usage
            checks["imputed_usage_median"] += 1
        tickets = _num(row.get("support_tickets_6m"))
        if tickets is None or tickets < 0:
            tickets = med_tickets
            checks["imputed_support_tickets_median"] += 1
        seen_ids.add(cid)
        clean.append({
            "customer_id": cid,
            "tenure_months": int(tenure),
            "contract_type": contract,
            "monthly_charges": round(monthly, 2),
            "total_charges": round(total, 2),
            "internet_service": internet,
            "phone_service": _yes_no(row.get("phone_service")),
            "streaming_tv": _yes_no(row.get("streaming_tv")),
            "tech_support": _yes_no(row.get("tech_support")),
            "payment_method": payment,
            "support_tickets_6m": int(min(tickets, 20)),
            "avg_monthly_usage_gb": round(usage, 1),
            "paperless_billing": _yes_no(row.get("paperless_billing")),
            "churn": CHURN_MAP[churn_raw],
        })
    dropped = sum(v for k, v in checks.items() if k.startswith("dropped_"))
    quality = {
        "raw_rows": len(raw), "clean_rows": len(clean), "dropped_rows": dropped,
        "retained_pct": round(100 * len(clean) / len(raw), 2) if raw else 0.0,
        "checks": dict(sorted(checks.items())),
        "medians_used_for_imputation": {
            "monthly_charges": med_monthly, "avg_monthly_usage_gb": med_usage,
            "support_tickets_6m": med_tickets},
        "missing_values_in_clean": {
            f: sum(1 for r in clean if r[f] in ("", None)) for f in CLEAN_FIELDS},
    }
    return clean, quality


# ------------------------------------------------------------------- stats
def pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return num / den if den else 0.0


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    rank = max(1, math.ceil(pct / 100 * len(ordered)))  # nearest-rank
    return ordered[rank - 1]


def tenure_band(tenure: int) -> str:
    if tenure <= 6:
        return "0–6"
    if tenure <= 12:
        return "7–12"
    if tenure <= 24:
        return "13–24"
    if tenure <= 48:
        return "25–48"
    return "49+"


def group_churn(rows: list[dict], key) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    out = []
    for name in sorted(groups):
        g = groups[name]
        churned = sum(r["churn"] for r in g)
        out.append({"group": name, "customers": len(g), "churned": churned,
                    "churn_rate": round(churned / len(g), 4),
                    "avg_monthly_charges": round(
                        sum(r["monthly_charges"] for r in g) / len(g), 2)})
    return out


def eda(rows: list[dict]) -> dict:
    numeric = ["tenure_months", "monthly_charges", "total_charges",
               "support_tickets_6m", "avg_monthly_usage_gb"]
    labels = [float(r["churn"]) for r in rows]
    return {
        "customers": len(rows),
        "churned": int(sum(labels)),
        "churn_rate": round(sum(labels) / len(rows), 4),
        "avg_monthly_charges": round(
            sum(r["monthly_charges"] for r in rows) / len(rows), 2),
        "median_monthly_charges": percentile(
            [r["monthly_charges"] for r in rows], 50),
        "monthly_charges_p90": percentile(
            [r["monthly_charges"] for r in rows], 90),
        "median_tenure_months": percentile(
            [float(r["tenure_months"]) for r in rows], 50),
        "by_contract": group_churn(rows, lambda r: r["contract_type"]),
        "by_tenure_band": sorted(
            group_churn(rows, lambda r: tenure_band(r["tenure_months"])),
            key=lambda g: ["0–6", "7–12", "13–24", "25–48", "49+"].index(g["group"])),
        "by_payment_method": group_churn(rows, lambda r: r["payment_method"]),
        "by_internet_service": group_churn(rows, lambda r: r["internet_service"]),
        "by_tech_support": group_churn(rows, lambda r: r["tech_support"]),
        "correlations_with_churn": {
            f: round(pearson([float(r[f]) for r in rows], labels), 4)
            for f in numeric},
    }


# ------------------------------------------------------------------ charts
def svg_bar_chart(title: str, groups: list[dict], value_key: str = "churn_rate",
                  fmt=lambda v: f"{100 * v:.1f}%", color: str = "#1d6f8e") -> str:
    width, row_h = 680, 36
    height = 56 + row_h * len(groups)
    max_v = max((g[value_key] for g in groups), default=1) or 1
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
             f'height="{height}" font-family="sans-serif">',
             f'<rect width="100%" height="100%" fill="white"/>',
             f'<text x="16" y="28" font-size="16" font-weight="bold">{title}</text>',
             f'<text x="16" y="46" font-size="11" fill="#666">Synthetic data</text>']
    for i, g in enumerate(groups):
        y = 60 + i * row_h
        w = max(2.0, 360 * g[value_key] / max_v)
        parts.append(f'<text x="16" y="{y + 16}" font-size="12">{g["group"]}</text>')
        parts.append(f'<rect x="190" y="{y}" width="{w:.1f}" height="20" '
                     f'rx="4" fill="{color}"/>')
        parts.append(f'<text x="{196 + w:.1f}" y="{y + 16}" font-size="12">'
                     f'{fmt(g[value_key])} (n={g["customers"]})</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def svg_roc_chart(curves: dict[str, list[dict]]) -> str:
    size, pad = 520, 56
    plot = size - 2 * pad
    colors = {"logistic_regression": "#1d6f8e", "naive_bayes": "#c0392b"}
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" '
             f'height="{size}" font-family="sans-serif">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<text x="16" y="28" font-size="16" font-weight="bold">'
             'ROC curves (test set, synthetic data)</text>',
             f'<line x1="{pad}" y1="{size - pad}" x2="{size - pad}" y2="{pad}" '
             'stroke="#bbb" stroke-dasharray="5 5"/>',
             f'<rect x="{pad}" y="{pad}" width="{plot}" height="{plot}" '
             'fill="none" stroke="#888"/>']
    for name, curve in curves.items():
        pts = " ".join(
            f"{pad + p['fpr'] * plot:.1f},{size - pad - p['tpr'] * plot:.1f}"
            for p in sorted(curve, key=lambda p: p["fpr"]))
        parts.append(f'<polyline points="{pts}" fill="none" '
                     f'stroke="{colors.get(name, "#333")}" stroke-width="2.5"/>')
    parts.append(f'<text x="{pad}" y="{size - 18}" font-size="12">'
                 'False positive rate</text>')
    parts.append(f'<text x="14" y="{pad}" font-size="12">True positive rate</text>')
    legend_y = pad + 22
    for name in curves:
        parts.append(f'<text x="{pad + 16}" y="{legend_y}" font-size="12" '
                     f'fill="{colors.get(name, "#333")}">■ {name.replace("_", " ")}</text>')
        legend_y += 18
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------- pipeline
def train_models(rows: list[dict], seed: int = SEED) -> dict:
    train, test = stratified_split(rows, test_fraction=0.25, seed=seed)
    encoder = FeatureEncoder().fit(train)
    X_train, y_train = encoder.transform(train), [r["churn"] for r in train]
    X_test, y_test = encoder.transform(test), [r["churn"] for r in test]

    logreg = LogisticRegressionGD().fit(X_train, y_train)
    nb = GaussianNaiveBayes().fit(X_train, y_train)
    results = {}
    for name, model in (("logistic_regression", logreg), ("naive_bayes", nb)):
        probs = model.predict_proba(X_test)
        metrics = classification_metrics(y_test, probs, threshold=0.5)
        metrics["threshold_sweep"] = threshold_sweep(y_test, probs)
        metrics["roc_curve"] = roc_curve(y_test, probs)
        results[name] = metrics
    coefficients = sorted(
        ({"feature": f, "weight": round(w, 4)}
         for f, w in zip(encoder.names, logreg.weights)),
        key=lambda c: abs(c["weight"]), reverse=True)
    # Score the full clean base with logistic regression for segmentation.
    all_probs = logreg.predict_proba(encoder.transform(rows))
    for row, p in zip(rows, all_probs):
        row["churn_probability"] = round(p, 4)
        row["risk_segment"] = risk_segment(p)
    return {
        "split": {"train_rows": len(train), "test_rows": len(test),
                  "train_churn_rate": round(sum(y_train) / len(y_train), 4),
                  "test_churn_rate": round(sum(y_test) / len(y_test), 4),
                  "seed": seed, "test_fraction": 0.25},
        "features": encoder.names,
        "models": results,
        "logistic_regression_coefficients": coefficients,
        "logistic_regression_final_train_loss": round(logreg.loss_history[-1], 4),
    }


def segment_summary(rows: list[dict]) -> dict:
    segments = {}
    for name in ("Low", "Medium", "High"):
        g = [r for r in rows if r["risk_segment"] == name]
        expected = sum(r["monthly_charges"] * r["churn_probability"] for r in g)
        segments[name] = {
            "customers": len(g),
            "share_pct": round(100 * len(g) / len(rows), 2) if rows else 0.0,
            "observed_churn_rate": round(
                sum(r["churn"] for r in g) / len(g), 4) if g else 0.0,
            "avg_predicted_probability": round(
                sum(r["churn_probability"] for r in g) / len(g), 4) if g else 0.0,
            "monthly_revenue": round(sum(r["monthly_charges"] for r in g), 2),
            "expected_monthly_revenue_at_risk": round(expected, 2),
            "annualised_revenue_at_risk": round(expected * 12, 2),
        }
    total_expected = sum(s["expected_monthly_revenue_at_risk"]
                         for s in segments.values())
    return {"segments": segments,
            "total_expected_monthly_revenue_at_risk": round(total_expected, 2),
            "total_annualised_revenue_at_risk": round(total_expected * 12, 2),
            "definition": "Low p<0.30, Medium 0.30<=p<0.60, High p>=0.60 "
                          "(logistic-regression probability, full clean base)"}


def write_database(rows: list[dict], db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(db_path)
    try:
        con.execute("""CREATE TABLE customers (
            customer_id TEXT PRIMARY KEY, tenure_months INTEGER,
            contract_type TEXT, monthly_charges REAL, total_charges REAL,
            internet_service TEXT, phone_service TEXT, streaming_tv TEXT,
            tech_support TEXT, payment_method TEXT,
            support_tickets_6m INTEGER, avg_monthly_usage_gb REAL,
            paperless_billing TEXT, churn INTEGER)""")
        con.execute("""CREATE TABLE predictions (
            customer_id TEXT PRIMARY KEY, churn_probability REAL,
            risk_segment TEXT, actual_churn INTEGER,
            FOREIGN KEY (customer_id) REFERENCES customers(customer_id))""")
        con.executemany(
            f"INSERT INTO customers VALUES ({','.join('?' * len(CLEAN_FIELDS))})",
            [[r[f] for f in CLEAN_FIELDS] for r in rows])
        con.executemany(
            "INSERT INTO predictions VALUES (?,?,?,?)",
            [[r["customer_id"], r["churn_probability"], r["risk_segment"],
              r["churn"]] for r in rows])
        con.execute("CREATE INDEX idx_customers_contract ON customers(contract_type)")
        con.execute("CREATE INDEX idx_predictions_segment ON predictions(risk_segment)")
        con.commit()
    finally:
        con.close()


def _pct(v: float) -> str:
    return f"{100 * v:.1f}%"


def _group_table(groups: list[dict]) -> str:
    lines = ["| Group | Customers | Churned | Churn rate | Avg monthly charges |",
             "|---|---:|---:|---:|---:|"]
    for g in groups:
        lines.append(f"| {g['group']} | {g['customers']:,} | {g['churned']:,} | "
                     f"{_pct(g['churn_rate'])} | ${g['avg_monthly_charges']:.2f} |")
    return "\n".join(lines)


def render_report(summary: dict) -> str:
    e, q = summary["eda"], summary["data_quality"]
    lr = summary["models"]["logistic_regression"]
    nb = summary["models"]["naive_bayes"]
    seg = summary["segments"]["segments"]
    split = summary["split"]
    coef = summary["logistic_regression_coefficients"][:8]
    sweep = "\n".join(
        f"| {r['threshold']:.1f} | {_pct(r['accuracy'])} | {_pct(r['precision'])} "
        f"| {_pct(r['recall'])} | {r['f1']:.3f} |"
        for r in lr["threshold_sweep"])
    coef_lines = "\n".join(f"| {c['feature']} | {c['weight']:+.3f} |" for c in coef)
    corr = "\n".join(f"| {k} | {v:+.3f} |"
                     for k, v in e["correlations_with_churn"].items())
    cm_lr, cm_nb = lr["confusion_matrix"], nb["confusion_matrix"]
    return f"""# Customer Churn Prediction & Retention Analytics — Report

> **⚠ Synthetic data.** Every customer and figure in this report is simulated
> by the seeded generator in this repository (`generate_dataset.py`, seed
> {split['seed']}). Nothing here describes a real company or real customers,
> and no number should be quoted as a market statistic. The value is the
> reproducible method: point the pipeline at a real, licensed dataset with
> the same schema and it re-runs unchanged.

**Author:** M Jai Vardhan Sai · Portfolio project, December 2026.

## Executive summary

- Clean base: **{e['customers']:,} customers** (from {q['raw_rows']:,} raw rows,
  {q['retained_pct']}% retained after cleaning); observed churn rate
  **{_pct(e['churn_rate'])}** ({e['churned']:,} churned).
- Logistic regression (gradient descent, from scratch) reaches test
  **ROC-AUC {lr['roc_auc']:.3f}**, accuracy {_pct(lr['accuracy'])},
  precision {_pct(lr['precision'])}, recall {_pct(lr['recall'])},
  F1 {lr['f1']:.3f} at threshold 0.50.
- Gaussian naive Bayes baseline: ROC-AUC {nb['roc_auc']:.3f},
  accuracy {_pct(nb['accuracy'])}, F1 {nb['f1']:.3f}. The comparison is
  reported honestly below — whichever model wins on this synthetic sample
  is stated, not assumed.
- **{seg['High']['customers']:,} customers ({seg['High']['share_pct']}%)** sit in the
  high-risk segment (predicted probability ≥ 0.60). Expected revenue at risk
  across the base is **${summary['segments']['total_expected_monthly_revenue_at_risk']:,.0f}/month**
  (${summary['segments']['total_annualised_revenue_at_risk']:,.0f} annualised), of which the
  high-risk segment accounts for ${seg['High']['expected_monthly_revenue_at_risk']:,.0f}/month.

## Methodology

1. **Generation** — seeded synthetic telecom-style customers (14 fields);
   churn drawn from a planted logistic model (tenure, contract, charges,
   support tickets, tech support, payment method, usage), then deliberate
   dirt injected (duplicates, missing values, casing/label variants,
   impossible values). See `DATA_DICTIONARY.md`.
2. **Cleaning/validation** — auditable rules in `report/DATA_QUALITY.md`:
   duplicates and unusable rows dropped; missing numerics median-imputed;
   missing payment method → `Unknown`; labels/categories normalised.
   Outputs: `data/customers_clean.csv`, `data/churn.db` (SQLite).
3. **Features** — numeric standardisation (mean/std fitted on the training
   split only, to avoid leakage), binary passthrough, one-hot encoding of
   contract / internet service / payment method
   ({len(summary['features'])} features total).
4. **Split** — stratified {split['train_rows']:,}/{split['test_rows']:,}
   train/test (seed {split['seed']}); churn rate
   {_pct(split['train_churn_rate'])} train vs {_pct(split['test_churn_rate'])} test.
5. **Models (from scratch, stdlib only)** — logistic regression via
   full-batch gradient descent with L2 regularisation; Gaussian naive Bayes
   as the baseline. Metrics: accuracy, precision, recall, F1, confusion
   matrix, ROC-AUC (rank/Mann–Whitney), threshold sweep.
6. **Segmentation** — logistic-regression probability on the full clean base:
   Low < 0.30, Medium 0.30–0.60, High ≥ 0.60. Expected revenue at risk =
   Σ monthly charges × predicted probability.

## Findings (synthetic sample)

### Churn by contract type
{_group_table(e['by_contract'])}

![Churn by contract](charts/churn_by_contract.svg)

### Churn by tenure band (months)
{_group_table(e['by_tenure_band'])}

![Churn by tenure band](charts/churn_by_tenure_band.svg)

### Churn by payment method
{_group_table(e['by_payment_method'])}

![Churn by payment method](charts/churn_by_payment_method.svg)

### Churn by internet service and tech support
{_group_table(e['by_internet_service'])}

{_group_table(e['by_tech_support'])}

### Correlation with churn (point-biserial Pearson)
| Numeric field | r |
|---|---:|
{corr}

Median monthly charges ${e['median_monthly_charges']:.2f} (p90
${e['monthly_charges_p90']:.2f}); median tenure {e['median_tenure_months']:.0f} months.

## Model comparison (held-out test set, threshold 0.50)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic regression (GD, from scratch) | {_pct(lr['accuracy'])} | {_pct(lr['precision'])} | {_pct(lr['recall'])} | {lr['f1']:.3f} | {lr['roc_auc']:.3f} |
| Gaussian naive Bayes (baseline) | {_pct(nb['accuracy'])} | {_pct(nb['precision'])} | {_pct(nb['recall'])} | {nb['f1']:.3f} | {nb['roc_auc']:.3f} |

Confusion matrices — logistic regression: TP {cm_lr['tp']}, FP {cm_lr['fp']},
TN {cm_lr['tn']}, FN {cm_lr['fn']}. Naive Bayes: TP {cm_nb['tp']},
FP {cm_nb['fp']}, TN {cm_nb['tn']}, FN {cm_nb['fn']}.

![ROC curves](charts/roc_curves.svg)

### Threshold analysis (logistic regression)
Lowering the threshold trades precision for recall — the right operating
point depends on the cost of a retention offer vs the value of a saved
customer, not on accuracy alone.

| Threshold | Accuracy | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|
{sweep}

### Largest logistic-regression coefficients (standardised/one-hot features)
| Feature | Weight |
|---|---:|
{coef_lines}

Positive weights raise predicted churn risk; negative weights lower it.
Coefficients are associational, not causal.

## Risk segments and revenue at risk

| Segment | Customers | Share | Observed churn | Avg predicted p | Monthly revenue | Expected at risk / month |
|---|---:|---:|---:|---:|---:|---:|
| Low (p<0.30) | {seg['Low']['customers']:,} | {seg['Low']['share_pct']}% | {_pct(seg['Low']['observed_churn_rate'])} | {seg['Low']['avg_predicted_probability']:.3f} | ${seg['Low']['monthly_revenue']:,.0f} | ${seg['Low']['expected_monthly_revenue_at_risk']:,.0f} |
| Medium (0.30–0.60) | {seg['Medium']['customers']:,} | {seg['Medium']['share_pct']}% | {_pct(seg['Medium']['observed_churn_rate'])} | {seg['Medium']['avg_predicted_probability']:.3f} | ${seg['Medium']['monthly_revenue']:,.0f} | ${seg['Medium']['expected_monthly_revenue_at_risk']:,.0f} |
| High (p≥0.60) | {seg['High']['customers']:,} | {seg['High']['share_pct']}% | {_pct(seg['High']['observed_churn_rate'])} | {seg['High']['avg_predicted_probability']:.3f} | ${seg['High']['monthly_revenue']:,.0f} | ${seg['High']['expected_monthly_revenue_at_risk']:,.0f} |

![Revenue at risk by segment](charts/revenue_at_risk_by_segment.svg)

## Retention recommendations (illustrative, for the synthetic base)

1. **Prioritise the high-risk segment** ({seg['High']['customers']:,} customers,
   ${seg['High']['expected_monthly_revenue_at_risk']:,.0f}/month expected at risk):
   proactive outreach, service review, and a contract-upgrade offer
   (month-to-month → annual) — contract type is among the strongest signals.
2. **Fix the support experience**: customers with repeated tickets churn
   more; trigger a save-play after the second ticket in six months and
   offer tech support to fibre customers who lack it.
3. **Nudge payment method**: electronic-check payers churn at a higher rate;
   incentivise autopay (card/bank transfer) with a small discount.
4. **Onboard early-tenure customers hard**: churn is concentrated in the
   first year — structured 30/60/90-day check-ins target the riskiest window.
5. **Choose the threshold by economics**: if a retention offer costs little
   relative to customer value, run at threshold ≈0.30–0.40 (higher recall);
   if offers are expensive, stay near 0.50–0.60 (higher precision).
6. **Measure honestly**: A/B test any save-play against a holdout; track
   calibration of predicted probabilities, not just AUC.

## Limitations

- **Synthetic data**: the planted signal is cleaner and more stationary than
  real churn; real performance would be lower and would drift over time.
- No causal identification — coefficients and group rates are associations.
- Single snapshot: no time-based validation, no censoring/survival analysis,
  no competitor, pricing-change or seasonality features.
- Median imputation and an `Unknown` payment category are simple, documented
  choices; multiple imputation or missingness indicators could do better.
- Revenue at risk assumes predicted probability × current monthly charges;
  it ignores margins, save-offer costs, and partial downgrades.
- Models are deliberately simple/from-scratch for transparency; gradient
  boosting or survival models would likely beat them on real data.

## Reproducibility

```bash
python3 generate_dataset.py   # seeded synthetic raw CSV
python3 analysis.py           # clean + EDA + models + report/dashboard
python3 -m unittest discover -s tests -v
```
"""


def render_quality_report(quality: dict) -> str:
    rows = "\n".join(f"| `{k}` | {v} |" for k, v in quality["checks"].items())
    med = quality["medians_used_for_imputation"]
    return f"""# Data Quality Report (synthetic data)

Raw rows: **{quality['raw_rows']:,}** → clean rows: **{quality['clean_rows']:,}**
({quality['retained_pct']}% retained, {quality['dropped_rows']} dropped).

## Cleaning/validation actions taken
| Check / action | Rows affected |
|---|---:|
{rows}

## Policy
- Duplicate `customer_id`: keep first occurrence, drop the rest.
- Dropped as unusable: missing ID, invalid churn label, tenure outside
  0–120 months, monthly charges ≤ 0 or > 200 (impossible outlier),
  unknown contract/internet category.
- Median imputation (medians from raw valid values): monthly charges
  ${med['monthly_charges']:.2f}, usage {med['avg_monthly_usage_gb']:.1f} GB,
  support tickets {med['support_tickets_6m']}.
- Missing/invalid total charges rebuilt as monthly × max(tenure, 1).
- Missing payment method kept as explicit `Unknown` category (modelled,
  not silently dropped). Casing/whitespace and `Y`/`N` labels normalised.
- Clean output contains no missing values in any of the 14 fields
  (verified by the test suite).
"""


def run(input_path: Path, data_dir: Path, report_dir: Path,
        seed: int = SEED) -> dict:
    with input_path.open(newline="", encoding="utf-8") as fh:
        raw = list(csv.DictReader(fh))
    rows, quality = clean_rows(raw)
    model_results = train_models(rows, seed=seed)
    summary = {
        "synthetic_data": True,
        "seed": seed,
        "data_quality": quality,
        "eda": eda(rows),
        "split": model_results["split"],
        "features": model_results["features"],
        "models": {name: {k: v for k, v in m.items() if k != "roc_curve"}
                   for name, m in model_results["models"].items()},
        "logistic_regression_coefficients":
            model_results["logistic_regression_coefficients"],
        "logistic_regression_final_train_loss":
            model_results["logistic_regression_final_train_loss"],
        "segments": segment_summary(rows),
    }
    data_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "charts").mkdir(parents=True, exist_ok=True)
    with (data_dir / "customers_clean.csv").open(
            "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CLEAN_FIELDS)
        writer.writeheader()
        writer.writerows({f: r[f] for f in CLEAN_FIELDS} for r in rows)
    write_database(rows, data_dir / "churn.db")

    e = summary["eda"]
    charts = {
        "churn_by_contract.svg": svg_bar_chart(
            "Churn rate by contract type", e["by_contract"]),
        "churn_by_tenure_band.svg": svg_bar_chart(
            "Churn rate by tenure band (months)", e["by_tenure_band"],
            color="#2e9e6b"),
        "churn_by_payment_method.svg": svg_bar_chart(
            "Churn rate by payment method", e["by_payment_method"],
            color="#7d5ba6"),
        "churn_by_internet_service.svg": svg_bar_chart(
            "Churn rate by internet service", e["by_internet_service"],
            color="#e07b39"),
        "roc_curves.svg": svg_roc_chart(
            {n: m["roc_curve"] for n, m in model_results["models"].items()}),
        "revenue_at_risk_by_segment.svg": svg_bar_chart(
            "Expected monthly revenue at risk by segment",
            [{"group": f"{name} risk", "customers": s["customers"],
              "value": s["expected_monthly_revenue_at_risk"]}
             for name, s in summary["segments"]["segments"].items()],
            value_key="value", fmt=lambda v: f"${v:,.0f}", color="#c0392b"),
    }
    for filename, svg in charts.items():
        (report_dir / "charts" / filename).write_text(svg, encoding="utf-8")
    (report_dir / "REPORT.md").write_text(render_report(summary), encoding="utf-8")
    (report_dir / "DATA_QUALITY.md").write_text(
        render_quality_report(quality), encoding="utf-8")
    (report_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    (report_dir / "dashboard.html").write_text(
        render_dashboard(rows, summary), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=ROOT / "data" / "customers_raw.csv")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "report")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    summary = run(args.input, args.data_dir, args.report_dir, args.seed)
    lr = summary["models"]["logistic_regression"]
    nb = summary["models"]["naive_bayes"]
    print(f"SYNTHETIC pipeline complete: {summary['eda']['customers']:,} clean "
          f"customers, churn rate {_pct(summary['eda']['churn_rate'])}")
    print(f"  logistic regression: AUC {lr['roc_auc']:.3f}  "
          f"accuracy {_pct(lr['accuracy'])}  F1 {lr['f1']:.3f}")
    print(f"  naive Bayes baseline: AUC {nb['roc_auc']:.3f}  "
          f"accuracy {_pct(nb['accuracy'])}  F1 {nb['f1']:.3f}")
    print(f"  report: {args.report_dir / 'REPORT.md'}")
    print(f"  dashboard: {args.report_dir / 'dashboard.html'}")


if __name__ == "__main__":
    main()
