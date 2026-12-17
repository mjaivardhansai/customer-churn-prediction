"""Tests for encoding, split, from-scratch models, metrics, segments."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from analysis import clean_rows, segment_summary
from generate_dataset import generate
from models import (FeatureEncoder, GaussianNaiveBayes, LogisticRegressionGD,
                    classification_metrics, confusion_matrix, feature_names,
                    risk_segment, roc_auc, roc_curve, sigmoid,
                    stratified_split, threshold_sweep)


def sample_rows(n=900, seed=21):
    clean, _ = clean_rows(generate(n, seed=seed))
    return clean


class TestEncodingAndSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = sample_rows()

    def test_feature_names_count(self):
        # 5 numeric + 4 binary + 3 contract + 3 internet + 5 payment
        self.assertEqual(len(feature_names()), 20)

    def test_encoder_vector_length_and_one_hot(self):
        enc = FeatureEncoder().fit(self.rows)
        vec = enc.transform_row(self.rows[0])
        self.assertEqual(len(vec), 20)
        self.assertEqual(sum(vec[9:12]), 1.0)    # contract one-hot
        self.assertEqual(sum(vec[15:20]), 1.0)   # payment one-hot

    def test_encoder_standardises_numeric(self):
        enc = FeatureEncoder().fit(self.rows)
        X = enc.transform(self.rows)
        tenure = [x[0] for x in X]
        self.assertAlmostEqual(sum(tenure) / len(tenure), 0.0, places=6)

    def test_encoder_requires_fit(self):
        with self.assertRaises(ValueError):
            FeatureEncoder().transform_row(self.rows[0])

    def test_split_sizes_and_no_overlap(self):
        train, test = stratified_split(self.rows, 0.25, seed=1)
        self.assertEqual(len(train) + len(test), len(self.rows))
        self.assertFalse({r["customer_id"] for r in train}
                         & {r["customer_id"] for r in test})

    def test_split_is_stratified(self):
        train, test = stratified_split(self.rows, 0.25, seed=1)
        rate = lambda rs: sum(r["churn"] for r in rs) / len(rs)
        self.assertAlmostEqual(rate(train), rate(test), delta=0.02)

    def test_split_seeded_reproducible(self):
        a = stratified_split(self.rows, 0.25, seed=9)
        b = stratified_split(self.rows, 0.25, seed=9)
        self.assertEqual([r["customer_id"] for r in a[1]],
                         [r["customer_id"] for r in b[1]])

    def test_split_rejects_bad_fraction(self):
        with self.assertRaises(ValueError):
            stratified_split(self.rows, 1.5)


class TestModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = sample_rows()
        train, test = stratified_split(cls.rows, 0.25, seed=4)
        cls.enc = FeatureEncoder().fit(train)
        cls.X_train = cls.enc.transform(train)
        cls.y_train = [r["churn"] for r in train]
        cls.X_test = cls.enc.transform(test)
        cls.y_test = [r["churn"] for r in test]

    def test_sigmoid(self):
        self.assertAlmostEqual(sigmoid(0), 0.5)
        self.assertGreater(sigmoid(5), 0.99)
        self.assertLess(sigmoid(-5), 0.01)

    def test_logistic_regression_learns(self):
        model = LogisticRegressionGD(iterations=300).fit(self.X_train, self.y_train)
        self.assertLess(model.loss_history[-1], model.loss_history[0])
        probs = model.predict_proba(self.X_test)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in probs))
        self.assertGreater(roc_auc(self.y_test, probs), 0.70)

    def test_naive_bayes_learns(self):
        model = GaussianNaiveBayes().fit(self.X_train, self.y_train)
        probs = model.predict_proba(self.X_test)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in probs))
        self.assertGreater(roc_auc(self.y_test, probs), 0.65)

    def test_models_beat_majority_baseline_accuracy(self):
        majority = max(sum(self.y_test), len(self.y_test) - sum(self.y_test)) \
            / len(self.y_test)
        model = LogisticRegressionGD(iterations=300).fit(self.X_train, self.y_train)
        acc = classification_metrics(
            self.y_test, model.predict_proba(self.X_test))["accuracy"]
        self.assertGreater(acc, majority)


class TestMetrics(unittest.TestCase):
    def test_confusion_matrix(self):
        cm = confusion_matrix([1, 1, 0, 0], [1, 0, 1, 0])
        self.assertEqual(cm, {"tp": 1, "fp": 1, "tn": 1, "fn": 1})

    def test_perfect_metrics(self):
        m = classification_metrics([0, 1], [0.1, 0.9])
        self.assertEqual((m["accuracy"], m["precision"], m["recall"], m["f1"]),
                         (1.0, 1.0, 1.0, 1.0))

    def test_roc_auc_perfect_and_reversed(self):
        self.assertEqual(roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertEqual(roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]), 0.0)

    def test_roc_auc_ties_give_half(self):
        self.assertEqual(roc_auc([0, 1], [0.5, 0.5]), 0.5)

    def test_roc_auc_single_class_raises(self):
        with self.assertRaises(ValueError):
            roc_auc([1, 1], [0.5, 0.6])

    def test_roc_curve_endpoints(self):
        curve = roc_curve([0, 1, 0, 1], [0.1, 0.9, 0.4, 0.6])
        self.assertEqual(curve[0]["tpr"], 0.0)
        self.assertEqual(curve[-1]["tpr"], 1.0)
        self.assertEqual(curve[-1]["fpr"], 1.0)

    def test_threshold_sweep_recall_monotonic(self):
        sweep = threshold_sweep([0, 1, 0, 1, 1], [0.1, 0.9, 0.4, 0.6, 0.35])
        recalls = [r["recall"] for r in sweep]
        self.assertEqual(recalls, sorted(recalls, reverse=True))
        self.assertEqual(len(sweep), 9)


class TestSegments(unittest.TestCase):
    def test_segment_boundaries(self):
        self.assertEqual(risk_segment(0.0), "Low")
        self.assertEqual(risk_segment(0.299), "Low")
        self.assertEqual(risk_segment(0.30), "Medium")
        self.assertEqual(risk_segment(0.599), "Medium")
        self.assertEqual(risk_segment(0.60), "High")
        self.assertEqual(risk_segment(1.0), "High")

    def test_segment_summary_revenue_at_risk(self):
        rows = [
            {"risk_segment": "High", "churn": 1, "monthly_charges": 100.0,
             "churn_probability": 0.8},
            {"risk_segment": "Low", "churn": 0, "monthly_charges": 50.0,
             "churn_probability": 0.1},
        ]
        s = segment_summary(rows)
        self.assertEqual(s["segments"]["High"]["expected_monthly_revenue_at_risk"], 80.0)
        self.assertEqual(s["total_expected_monthly_revenue_at_risk"], 85.0)
        self.assertEqual(s["total_annualised_revenue_at_risk"], 1020.0)


if __name__ == "__main__":
    unittest.main()
