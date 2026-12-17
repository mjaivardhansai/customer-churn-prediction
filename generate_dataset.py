#!/usr/bin/env python3
"""Generate the seeded SYNTHETIC telecom customer dataset.

⚠ SYNTHETIC DATA: every customer is simulated by this script. No real
customer, company or churn figure is represented. The churn label is drawn
from a planted logistic model (see ``churn_probability``) so the downstream
models have a real, learnable — but imperfect — signal to recover.

Deliberate dirt is injected after generation (duplicates, missing values,
inconsistent casing/labels, a few impossible values) so the cleaning
pipeline in ``analysis.py`` has something auditable to fix.

Standard library only. Usage:
    python3 generate_dataset.py [--rows 3200] [--seed 20261218]
                                [--out data/customers_raw.csv]
"""
from __future__ import annotations

import argparse
import csv
import math
import random
from pathlib import Path

DEFAULT_ROWS = 3200
DEFAULT_SEED = 20261218
DEFAULT_OUT = Path(__file__).parent / "data" / "customers_raw.csv"

FIELDS = [
    "customer_id", "tenure_months", "contract_type", "monthly_charges",
    "total_charges", "internet_service", "phone_service", "streaming_tv",
    "tech_support", "payment_method", "support_tickets_6m",
    "avg_monthly_usage_gb", "paperless_billing", "churn",
]

CONTRACTS = ["Month-to-month", "One year", "Two year"]
INTERNET = ["Fiber optic", "DSL", "No internet"]
PAYMENTS = ["Electronic check", "Credit card", "Bank transfer", "Mailed check"]


def _choice(rng: random.Random, options, weights):
    return rng.choices(options, weights=weights, k=1)[0]


def churn_probability(row: dict) -> float:
    """Planted ground-truth churn probability (logistic model).

    Signal: short tenure, month-to-month contracts, high monthly charges,
    many support tickets, electronic-check payment and no tech support all
    raise churn risk; long tenure / two-year contracts lower it.
    """
    logit = -0.55
    logit += -0.038 * row["tenure_months"]
    logit += {"Month-to-month": 1.05, "One year": -0.25, "Two year": -0.95}[
        row["contract_type"]]
    logit += 0.020 * (row["monthly_charges"] - 65.0)
    logit += 0.34 * row["support_tickets_6m"]
    logit += -0.55 if row["tech_support"] == "Yes" else 0.0
    logit += 0.45 if row["payment_method"] == "Electronic check" else 0.0
    logit += 0.35 if row["internet_service"] == "Fiber optic" else 0.0
    logit += -0.35 if row["internet_service"] == "No internet" else 0.0
    logit += 0.22 if row["paperless_billing"] == "Yes" else 0.0
    logit += -0.004 * row["avg_monthly_usage_gb"]
    return 1.0 / (1.0 + math.exp(-logit))


def generate_row(rng: random.Random, index: int) -> dict:
    contract = _choice(rng, CONTRACTS, [0.52, 0.26, 0.22])
    # Longer contracts correlate with longer tenure.
    tenure_cap = {"Month-to-month": 60, "One year": 72, "Two year": 84}[contract]
    tenure = max(0, min(tenure_cap, int(rng.expovariate(1 / 30.0))))
    internet = _choice(rng, INTERNET, [0.44, 0.38, 0.18])
    streaming = "Yes" if internet != "No internet" and rng.random() < 0.45 else "No"
    tech = "Yes" if internet != "No internet" and rng.random() < 0.38 else "No"
    phone = "Yes" if rng.random() < 0.88 else "No"
    base = {"Fiber optic": 78.0, "DSL": 52.0, "No internet": 22.0}[internet]
    monthly = base + (12.0 if streaming == "Yes" else 0.0) \
        + (6.0 if tech == "Yes" else 0.0) + (8.0 if phone == "Yes" else 0.0) \
        + rng.gauss(0, 9.0)
    monthly = round(max(18.0, min(125.0, monthly)), 2)
    usage = 0.0 if internet == "No internet" else round(
        max(2.0, rng.gauss(95 if internet == "Fiber optic" else 45, 38)), 1)
    tickets = min(8, max(0, int(rng.expovariate(1 / 1.1))))
    row = {
        "customer_id": f"CUST-{index:05d}",
        "tenure_months": tenure,
        "contract_type": contract,
        "monthly_charges": monthly,
        "total_charges": round(monthly * max(tenure, 1) * rng.uniform(0.94, 1.04), 2),
        "internet_service": internet,
        "phone_service": phone,
        "streaming_tv": streaming,
        "tech_support": tech,
        "payment_method": _choice(rng, PAYMENTS, [0.34, 0.27, 0.22, 0.17]),
        "support_tickets_6m": tickets,
        "avg_monthly_usage_gb": usage,
        "paperless_billing": "Yes" if rng.random() < 0.58 else "No",
    }
    row["churn"] = "Yes" if rng.random() < churn_probability(row) else "No"
    return row


def inject_dirt(rows: list[dict], rng: random.Random) -> list[dict]:
    """Add documented, deliberate data-quality defects (~4% of rows)."""
    dirty = [dict(r) for r in rows]
    n = len(dirty)
    for _ in range(max(1, n // 100)):            # duplicate customer rows
        dirty.append(dict(rng.choice(rows)))
    for row in dirty:
        r = rng.random()
        if r < 0.012:
            row["monthly_charges"] = ""           # missing numeric
        elif r < 0.022:
            row["total_charges"] = ""
        elif r < 0.030:
            row["payment_method"] = ""            # missing category
        elif r < 0.036:
            row["avg_monthly_usage_gb"] = ""
        elif r < 0.040:
            row["support_tickets_6m"] = ""
        elif r < 0.044:
            row["contract_type"] = " " + row["contract_type"].lower() + " "
        elif r < 0.048:
            row["churn"] = {"Yes": "Y", "No": "N"}[row["churn"]]
        elif r < 0.050:
            row["monthly_charges"] = 999.99       # impossible outlier
        elif r < 0.052:
            row["tenure_months"] = -rng.randint(1, 6)  # impossible tenure
    rng.shuffle(dirty)
    return dirty


def generate(rows: int = DEFAULT_ROWS, seed: int = DEFAULT_SEED) -> list[dict]:
    rng = random.Random(seed)
    clean = [generate_row(rng, i + 1) for i in range(rows)]
    return inject_dirt(clean, rng)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    rows = generate(args.rows, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    churn = sum(1 for r in rows if str(r["churn"]).strip().lower() in ("yes", "y"))
    print(f"SYNTHETIC dataset written: {args.out} "
          f"({len(rows)} raw rows incl. deliberate dirt, seed={args.seed}, "
          f"raw churn-labelled rows={churn})")


if __name__ == "__main__":
    main()
