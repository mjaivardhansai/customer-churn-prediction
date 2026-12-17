# Changelog

All notable changes to this project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/);
versioning follows [Semantic Versioning](https://semver.org/).

## [1.0.0] — 2026-12-18

Initial release. Data is **synthetic** throughout (seeded generator,
planted churn signal, deliberate data-quality defects).

### Added
- Seeded synthetic telecom/subscription dataset generator
  (`generate_dataset.py`): 3,200 base customers, 14 fields, documented
  generation model in `DATA_DICTIONARY.md`.
- Cleaning/validation pipeline with auditable `report/DATA_QUALITY.md`;
  clean CSV (3,186 rows) and SQLite DB (`customers`, `predictions`).
- EDA: churn by contract / tenure band / payment / internet service /
  tech support, percentiles, correlations with churn.
- Feature engineering (standardisation fitted on train only, one-hot
  encoding) and seeded stratified 75/25 train/test split.
- From-scratch models (stdlib only): logistic regression via gradient
  descent with L2 (test ROC-AUC 0.827) vs Gaussian naive Bayes baseline
  (ROC-AUC 0.805); accuracy/precision/recall/F1, confusion matrices,
  ROC-AUC implementation, threshold sweep, honest comparison.
- Low/Medium/High churn-risk segments with expected revenue at risk
  ($85,137/month synthetic) and retention recommendations.
- Executive `report/REPORT.md`, six SVG charts, `report/summary.json`,
  and a self-contained interactive `report/dashboard.html`
  (filters recompute KPIs/charts in-browser; no CDN).
- `queries.sql`: 12 advanced SQLite queries (CTEs, window functions,
  percentiles, calibration deciles), executed by the test suite.
- 53 automated `unittest` tests: generation, cleaning, encoding, split,
  model training, metrics/AUC, segments, SQL execution, dashboard.
- Professional README, Dockerfile + docker-compose, GitHub Actions CI
  (Python 3.10–3.12), MIT LICENSE, this changelog, `.gitignore`.
