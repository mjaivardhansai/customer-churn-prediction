# Customer Churn Prediction & Retention Analytics — Report

> **⚠ Synthetic data.** Every customer and figure in this report is simulated
> by the seeded generator in this repository (`generate_dataset.py`, seed
> 20261218). Nothing here describes a real company or real customers,
> and no number should be quoted as a market statistic. The value is the
> reproducible method: point the pipeline at a real, licensed dataset with
> the same schema and it re-runs unchanged.

**Author:** M Jai Vardhan Sai · Portfolio project, December 2026.

## Executive summary

- Clean base: **3,186 customers** (from 3,232 raw rows,
  98.58% retained after cleaning); observed churn rate
  **34.4%** (1,095 churned).
- Logistic regression (gradient descent, from scratch) reaches test
  **ROC-AUC 0.827**, accuracy 76.8%,
  precision 69.1%, recall 58.8%,
  F1 0.635 at threshold 0.50.
- Gaussian naive Bayes baseline: ROC-AUC 0.805,
  accuracy 73.3%, F1 0.636. The comparison is
  reported honestly below — whichever model wins on this synthetic sample
  is stated, not assumed.
- **611 customers (19.18%)** sit in the
  high-risk segment (predicted probability ≥ 0.60). Expected revenue at risk
  across the base is **$85,137/month**
  ($1,021,646 annualised), of which the
  high-risk segment accounts for $38,043/month.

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
   (20 features total).
4. **Split** — stratified 2,389/797
   train/test (seed 20261218); churn rate
   34.4% train vs 34.4% test.
5. **Models (from scratch, stdlib only)** — logistic regression via
   full-batch gradient descent with L2 regularisation; Gaussian naive Bayes
   as the baseline. Metrics: accuracy, precision, recall, F1, confusion
   matrix, ROC-AUC (rank/Mann–Whitney), threshold sweep.
6. **Segmentation** — logistic-regression probability on the full clean base:
   Low < 0.30, Medium 0.30–0.60, High ≥ 0.60. Expected revenue at risk =
   Σ monthly charges × predicted probability.

## Findings (synthetic sample)

### Churn by contract type
| Group | Customers | Churned | Churn rate | Avg monthly charges |
|---|---:|---:|---:|---:|
| Month-to-month | 1,681 | 814 | 48.4% | $71.38 |
| One year | 824 | 188 | 22.8% | $70.71 |
| Two year | 681 | 93 | 13.7% | $70.30 |

![Churn by contract](charts/churn_by_contract.svg)

### Churn by tenure band (months)
| Group | Customers | Churned | Churn rate | Avg monthly charges |
|---|---:|---:|---:|---:|
| 0–6 | 647 | 326 | 50.4% | $70.97 |
| 7–12 | 462 | 205 | 44.4% | $71.32 |
| 13–24 | 672 | 271 | 40.3% | $71.91 |
| 25–48 | 776 | 217 | 28.0% | $71.05 |
| 49+ | 629 | 76 | 12.1% | $69.64 |

![Churn by tenure band](charts/churn_by_tenure_band.svg)

### Churn by payment method
| Group | Customers | Churned | Churn rate | Avg monthly charges |
|---|---:|---:|---:|---:|
| Bank transfer | 680 | 211 | 31.0% | $72.57 |
| Credit card | 918 | 297 | 32.4% | $70.35 |
| Electronic check | 1,028 | 399 | 38.8% | $71.51 |
| Mailed check | 533 | 180 | 33.8% | $69.11 |
| Unknown | 27 | 8 | 29.6% | $68.60 |

![Churn by payment method](charts/churn_by_payment_method.svg)

### Churn by internet service and tech support
| Group | Customers | Churned | Churn rate | Avg monthly charges |
|---|---:|---:|---:|---:|
| DSL | 1,249 | 385 | 30.8% | $66.52 |
| Fiber optic | 1,360 | 591 | 43.5% | $92.48 |
| No internet | 577 | 119 | 20.6% | $29.96 |

| Group | Customers | Churned | Churn rate | Avg monthly charges |
|---|---:|---:|---:|---:|
| No | 2,209 | 774 | 35.0% | $65.10 |
| Yes | 977 | 321 | 32.9% | $84.26 |

### Correlation with churn (point-biserial Pearson)
| Numeric field | r |
|---|---:|
| tenure_months | -0.296 |
| monthly_charges | +0.181 |
| total_charges | -0.193 |
| support_tickets_6m | +0.111 |
| avg_monthly_usage_gb | +0.116 |

Median monthly charges $74.44 (p90
$100.70); median tenure 21 months.

## Model comparison (held-out test set, threshold 0.50)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic regression (GD, from scratch) | 76.8% | 69.1% | 58.8% | 0.635 | 0.827 |
| Gaussian naive Bayes (baseline) | 73.3% | 59.8% | 67.9% | 0.636 | 0.805 |

Confusion matrices — logistic regression: TP 161, FP 72,
TN 451, FN 113. Naive Bayes: TP 186,
FP 125, TN 398, FN 88.

![ROC curves](charts/roc_curves.svg)

### Threshold analysis (logistic regression)
Lowering the threshold trades precision for recall — the right operating
point depends on the cost of a retention offer vs the value of a saved
customer, not on accuracy alone.

| Threshold | Accuracy | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|
| 0.1 | 52.2% | 41.8% | 98.9% | 0.587 |
| 0.2 | 64.5% | 49.1% | 90.1% | 0.636 |
| 0.3 | 71.8% | 56.1% | 81.8% | 0.666 |
| 0.4 | 76.4% | 63.7% | 73.0% | 0.680 |
| 0.5 | 76.8% | 69.1% | 58.8% | 0.635 |
| 0.6 | 75.4% | 73.5% | 44.5% | 0.555 |
| 0.7 | 72.1% | 83.3% | 23.7% | 0.369 |
| 0.8 | 67.1% | 73.1% | 6.9% | 0.127 |
| 0.9 | 65.7% | 100.0% | 0.4% | 0.007 |

### Largest logistic-regression coefficients (standardised/one-hot features)
| Feature | Weight |
|---|---:|
| contract_type=Two year | -1.089 |
| contract_type=Month-to-month | +0.863 |
| tenure_months | -0.826 |
| tech_support | -0.526 |
| monthly_charges | +0.495 |
| contract_type=One year | -0.474 |
| internet_service=DSL | -0.357 |
| internet_service=No internet | -0.352 |

Positive weights raise predicted churn risk; negative weights lower it.
Coefficients are associational, not causal.

## Risk segments and revenue at risk

| Segment | Customers | Share | Observed churn | Avg predicted p | Monthly revenue | Expected at risk / month |
|---|---:|---:|---:|---:|---:|---:|
| Low (p<0.30) | 1,585 | 49.75% | 14.0% | 0.144 | $101,167 | $15,470 |
| Medium (0.30–0.60) | 990 | 31.07% | 43.2% | 0.437 | $72,252 | $31,624 |
| High (p≥0.60) | 611 | 19.18% | 72.8% | 0.717 | $52,711 | $38,043 |

![Revenue at risk by segment](charts/revenue_at_risk_by_segment.svg)

## Retention recommendations (illustrative, for the synthetic base)

1. **Prioritise the high-risk segment** (611 customers,
   $38,043/month expected at risk):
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
