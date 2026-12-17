# Data Quality Report (synthetic data)

Raw rows: **3,232** → clean rows: **3,186**
(98.58% retained, 46 dropped).

## Cleaning/validation actions taken
| Check / action | Rows affected |
|---|---:|
| `dropped_duplicate_customer_id` | 32 |
| `dropped_impossible_monthly_charges` | 3 |
| `dropped_invalid_tenure` | 11 |
| `imputed_monthly_charges_median` | 41 |
| `imputed_support_tickets_median` | 16 |
| `imputed_total_charges_from_monthly_x_tenure` | 35 |
| `imputed_usage_median` | 14 |
| `normalised_churn_label` | 14 |
| `normalised_contract_type` | 13 |
| `payment_method_set_unknown` | 27 |

## Policy
- Duplicate `customer_id`: keep first occurrence, drop the rest.
- Dropped as unusable: missing ID, invalid churn label, tenure outside
  0–120 months, monthly charges ≤ 0 or > 200 (impossible outlier),
  unknown contract/internet category.
- Median imputation (medians from raw valid values): monthly charges
  $74.44, usage 58.4 GB,
  support tickets 0.
- Missing/invalid total charges rebuilt as monthly × max(tenure, 1).
- Missing payment method kept as explicit `Unknown` category (modelled,
  not silently dropped). Casing/whitespace and `Y`/`N` labels normalised.
- Clean output contains no missing values in any of the 14 fields
  (verified by the test suite).
