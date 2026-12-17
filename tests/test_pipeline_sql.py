"""End-to-end pipeline, SQL execution and dashboard tests (synthetic)."""
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import analysis
import generate_dataset
from dashboard import render_dashboard

ROOT = Path(__file__).parent.parent


def split_sql(text: str) -> list[str]:
    statements, buffer = [], ""
    for line in text.splitlines():
        if line.strip().startswith("--"):
            continue
        buffer += line + "\n"
        if ";" in line:
            statements.append(buffer.strip().rstrip(";"))
            buffer = ""
    return [s for s in statements if s]


class TestPipelineAndSQL(unittest.TestCase):
    """Run the real pipeline once into temp dirs; reuse its outputs."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        base = Path(cls.tmp.name)
        raw = base / "raw.csv"
        rows = generate_dataset.generate(1200, seed=99)
        import csv
        with raw.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=generate_dataset.FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        cls.data_dir, cls.report_dir = base / "data", base / "report"
        cls.summary = analysis.run(raw, cls.data_dir, cls.report_dir, seed=99)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_outputs_exist(self):
        for path in [self.data_dir / "customers_clean.csv",
                     self.data_dir / "churn.db",
                     self.report_dir / "REPORT.md",
                     self.report_dir / "DATA_QUALITY.md",
                     self.report_dir / "summary.json",
                     self.report_dir / "dashboard.html"]:
            self.assertTrue(path.exists(), path)
        self.assertEqual(len(list((self.report_dir / "charts").glob("*.svg"))), 6)

    def test_summary_structure_and_synthetic_flag(self):
        self.assertTrue(self.summary["synthetic_data"])
        for model in ("logistic_regression", "naive_bayes"):
            m = self.summary["models"][model]
            for key in ("accuracy", "precision", "recall", "f1", "roc_auc",
                        "confusion_matrix", "threshold_sweep"):
                self.assertIn(key, m)
        saved = json.loads((self.report_dir / "summary.json").read_text())
        self.assertEqual(saved["eda"]["customers"], self.summary["eda"]["customers"])

    def test_report_mentions_synthetic_and_limitations(self):
        text = (self.report_dir / "REPORT.md").read_text()
        for needle in ("Synthetic data", "Executive summary", "Methodology",
                       "Limitations", "Retention recommendations",
                       "naive Bayes", "Threshold analysis"):
            self.assertIn(needle, text)

    def test_charts_are_svg(self):
        for chart in (self.report_dir / "charts").glob("*.svg"):
            self.assertIn("<svg", chart.read_text())

    def test_dashboard_self_contained_no_cdn(self):
        html = (self.report_dir / "dashboard.html").read_text()
        self.assertNotIn("http://", html)
        self.assertNotIn("https://", html)
        self.assertIn("Synthetic data", html)
        for element_id in ("f-contract", "f-internet", "f-payment",
                           "f-segment", "kpis"):
            self.assertIn(element_id, html)

    def test_dashboard_renderer_directly(self):
        rows = [{"tenure_months": 3, "contract_type": "Month-to-month",
                 "monthly_charges": 80.0, "internet_service": "DSL",
                 "payment_method": "Credit card", "tech_support": "No",
                 "support_tickets_6m": 2, "churn": 1,
                 "churn_probability": 0.7, "risk_segment": "High"}]
        html = render_dashboard(rows, self.summary)
        self.assertIn("Month-to-month", html)

    def test_sql_queries_all_execute(self):
        queries = split_sql((ROOT / "queries.sql").read_text())
        self.assertGreaterEqual(len(queries), 10)
        con = sqlite3.connect(self.data_dir / "churn.db")
        try:
            for i, query in enumerate(queries, 1):
                rows = con.execute(query).fetchall()
                self.assertTrue(rows, f"Q{i} returned no rows")
        finally:
            con.close()

    def test_sql_headline_matches_python(self):
        con = sqlite3.connect(self.data_dir / "churn.db")
        try:
            customers, churned = con.execute(
                "SELECT COUNT(*), SUM(churn) FROM customers").fetchone()
            segments = con.execute(
                "SELECT COUNT(DISTINCT risk_segment) FROM predictions").fetchone()[0]
        finally:
            con.close()
        self.assertEqual(customers, self.summary["eda"]["customers"])
        self.assertEqual(churned, self.summary["eda"]["churned"])
        self.assertEqual(segments, 3)

    def test_predictions_cover_every_customer(self):
        con = sqlite3.connect(self.data_dir / "churn.db")
        try:
            n_customers = con.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
            n_pred, lo, hi = con.execute(
                "SELECT COUNT(*), MIN(churn_probability), "
                "MAX(churn_probability) FROM predictions").fetchone()
        finally:
            con.close()
        self.assertEqual(n_customers, n_pred)
        self.assertTrue(0.0 <= lo <= hi <= 1.0)


if __name__ == "__main__":
    unittest.main()
