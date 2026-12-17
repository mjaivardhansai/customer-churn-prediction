"""Tests for synthetic generation + cleaning/validation (synthetic data)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from analysis import clean_rows, eda, group_churn, pearson, percentile, tenure_band
from generate_dataset import FIELDS, churn_probability, generate, generate_row
import random


def raw_row(**overrides):
    row = {
        "customer_id": "CUST-00001", "tenure_months": "12",
        "contract_type": "Month-to-month", "monthly_charges": "70.00",
        "total_charges": "840.00", "internet_service": "DSL",
        "phone_service": "Yes", "streaming_tv": "No", "tech_support": "No",
        "payment_method": "Credit card", "support_tickets_6m": "1",
        "avg_monthly_usage_gb": "40.0", "paperless_billing": "Yes",
        "churn": "No",
    }
    row.update(overrides)
    return row


class TestGeneration(unittest.TestCase):
    def test_field_count_and_names(self):
        self.assertEqual(len(FIELDS), 14)
        self.assertIn("churn", FIELDS)

    def test_seeded_generation_is_reproducible(self):
        self.assertEqual(generate(50, seed=7), generate(50, seed=7))

    def test_different_seed_differs(self):
        self.assertNotEqual(generate(50, seed=7), generate(50, seed=8))

    def test_default_size_at_least_3000_raw(self):
        self.assertGreaterEqual(len(generate()), 3000)

    def test_planted_signal_direction(self):
        rng = random.Random(1)
        base = generate_row(rng, 1)
        risky = dict(base, tenure_months=1, contract_type="Month-to-month",
                     support_tickets_6m=5, tech_support="No",
                     payment_method="Electronic check")
        safe = dict(base, tenure_months=72, contract_type="Two year",
                    support_tickets_6m=0, tech_support="Yes",
                    payment_method="Credit card")
        self.assertGreater(churn_probability(risky), churn_probability(safe))

    def test_probability_in_unit_interval(self):
        rng = random.Random(2)
        for i in range(100):
            p = churn_probability(generate_row(rng, i))
            self.assertTrue(0.0 < p < 1.0)

    def test_dirt_is_present(self):
        rows = generate(500, seed=3)
        ids = [r["customer_id"] for r in rows]
        self.assertTrue(len(ids) != len(set(ids)) or
                        any(r["monthly_charges"] == "" for r in rows))


class TestCleaning(unittest.TestCase):
    def test_clean_row_passes_through_typed(self):
        clean, q = clean_rows([raw_row()])
        self.assertEqual(q["clean_rows"], 1)
        self.assertEqual(clean[0]["tenure_months"], 12)
        self.assertEqual(clean[0]["churn"], 0)

    def test_duplicate_id_dropped(self):
        clean, q = clean_rows([raw_row(), raw_row()])
        self.assertEqual(len(clean), 1)
        self.assertEqual(q["checks"]["dropped_duplicate_customer_id"], 1)

    def test_missing_monthly_imputed_with_median(self):
        rows = [raw_row(customer_id="A", monthly_charges="60"),
                raw_row(customer_id="B", monthly_charges="80"),
                raw_row(customer_id="C", monthly_charges="")]
        clean, q = clean_rows(rows)
        self.assertEqual(q["checks"]["imputed_monthly_charges_median"], 1)
        self.assertEqual(clean[2]["monthly_charges"], 70.0)

    def test_impossible_monthly_dropped(self):
        clean, q = clean_rows([raw_row(monthly_charges="999.99")])
        self.assertEqual(clean, [])
        self.assertIn("dropped_impossible_monthly_charges", q["checks"])

    def test_negative_tenure_dropped(self):
        clean, _ = clean_rows([raw_row(tenure_months="-3")])
        self.assertEqual(clean, [])

    def test_missing_payment_becomes_unknown(self):
        clean, _ = clean_rows([raw_row(payment_method="")])
        self.assertEqual(clean[0]["payment_method"], "Unknown")

    def test_contract_casing_normalised(self):
        clean, q = clean_rows([raw_row(contract_type=" month-to-month ")])
        self.assertEqual(clean[0]["contract_type"], "Month-to-month")
        self.assertEqual(q["checks"]["normalised_contract_type"], 1)

    def test_yn_churn_label_normalised(self):
        clean, _ = clean_rows([raw_row(churn="Y")])
        self.assertEqual(clean[0]["churn"], 1)

    def test_invalid_churn_dropped(self):
        clean, _ = clean_rows([raw_row(churn="maybe")])
        self.assertEqual(clean, [])

    def test_missing_total_rebuilt(self):
        clean, _ = clean_rows([raw_row(total_charges="")])
        self.assertEqual(clean[0]["total_charges"], 840.0)

    def test_no_missing_values_after_cleaning_full_sample(self):
        clean, q = clean_rows(generate(800, seed=11))
        self.assertTrue(all(v == 0 for v in q["missing_values_in_clean"].values()))
        self.assertGreater(q["retained_pct"], 95)


class TestStats(unittest.TestCase):
    def test_pearson_perfect(self):
        self.assertAlmostEqual(pearson([1, 2, 3], [2, 4, 6]), 1.0)
        self.assertAlmostEqual(pearson([1, 2, 3], [6, 4, 2]), -1.0)

    def test_percentile_nearest_rank(self):
        self.assertEqual(percentile(list(range(1, 101)), 50), 50)
        self.assertEqual(percentile(list(range(1, 101)), 90), 90)

    def test_tenure_bands(self):
        self.assertEqual(tenure_band(0), "0–6")
        self.assertEqual(tenure_band(12), "7–12")
        self.assertEqual(tenure_band(60), "49+")

    def test_group_churn(self):
        rows = [{"contract_type": "A", "churn": 1, "monthly_charges": 10.0},
                {"contract_type": "A", "churn": 0, "monthly_charges": 20.0}]
        g = group_churn(rows, lambda r: r["contract_type"])[0]
        self.assertEqual(g["churn_rate"], 0.5)

    def test_eda_on_generated_sample(self):
        clean, _ = clean_rows(generate(600, seed=5))
        result = eda(clean)
        self.assertEqual(result["customers"], len(clean))
        self.assertTrue(0 < result["churn_rate"] < 1)
        self.assertLess(result["correlations_with_churn"]["tenure_months"], 0)


if __name__ == "__main__":
    unittest.main()
