"""From-scratch ML for churn prediction — Python standard library only.

Implements, with no third-party code:
  * feature engineering (numeric standardisation fitted on train only,
    binary passthrough, one-hot encoding of categoricals),
  * a seeded stratified train/test split,
  * logistic regression trained by full-batch gradient descent with L2,
  * a Gaussian naive Bayes baseline,
  * metrics: accuracy, precision, recall, F1, confusion matrix,
    ROC curve + ROC-AUC (rank / Mann-Whitney formulation),
    and a decision-threshold sweep.
"""
from __future__ import annotations

import math
import random

NUMERIC = ["tenure_months", "monthly_charges", "total_charges",
           "support_tickets_6m", "avg_monthly_usage_gb"]
BINARY = ["phone_service", "streaming_tv", "tech_support", "paperless_billing"]
CATEGORICAL = {
    "contract_type": ["Month-to-month", "One year", "Two year"],
    "internet_service": ["DSL", "Fiber optic", "No internet"],
    "payment_method": ["Bank transfer", "Credit card", "Electronic check",
                       "Mailed check", "Unknown"],
}


def feature_names() -> list[str]:
    names = list(NUMERIC) + list(BINARY)
    for field, values in CATEGORICAL.items():
        names += [f"{field}={v}" for v in values]
    return names


class FeatureEncoder:
    """Standardise numerics (train statistics only) + one-hot encode."""

    def __init__(self) -> None:
        self.means: dict[str, float] = {}
        self.stds: dict[str, float] = {}
        self.names = feature_names()

    def fit(self, rows: list[dict]) -> "FeatureEncoder":
        for field in NUMERIC:
            values = [float(r[field]) for r in rows]
            mean = sum(values) / len(values)
            var = sum((v - mean) ** 2 for v in values) / len(values)
            self.means[field] = mean
            self.stds[field] = math.sqrt(var) or 1.0
        return self

    def transform_row(self, row: dict) -> list[float]:
        if not self.means:
            raise ValueError("FeatureEncoder must be fitted before transform")
        vector = [(float(row[f]) - self.means[f]) / self.stds[f] for f in NUMERIC]
        vector += [1.0 if row[f] == "Yes" else 0.0 for f in BINARY]
        for field, values in CATEGORICAL.items():
            vector += [1.0 if row[field] == v else 0.0 for v in values]
        return vector

    def transform(self, rows: list[dict]) -> list[list[float]]:
        return [self.transform_row(r) for r in rows]


def stratified_split(rows: list[dict], test_fraction: float = 0.25,
                     seed: int = 20261218) -> tuple[list[dict], list[dict]]:
    """Seeded split preserving the churn rate in both partitions."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    rng = random.Random(seed)
    train, test = [], []
    for label in (0, 1):
        group = [r for r in rows if int(r["churn"]) == label]
        rng.shuffle(group)
        cut = round(len(group) * test_fraction)
        test += group[:cut]
        train += group[cut:]
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


class LogisticRegressionGD:
    """Binary logistic regression, full-batch gradient descent + L2."""

    def __init__(self, learning_rate: float = 0.15, iterations: int = 900,
                 l2: float = 0.01) -> None:
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.l2 = l2
        self.weights: list[float] = []
        self.bias = 0.0
        self.loss_history: list[float] = []

    def fit(self, X: list[list[float]], y: list[int]) -> "LogisticRegressionGD":
        n, d = len(X), len(X[0])
        self.weights = [0.0] * d
        self.bias = 0.0
        self.loss_history = []
        for _ in range(self.iterations):
            grad_w = [0.0] * d
            grad_b = 0.0
            loss = 0.0
            for xi, yi in zip(X, y):
                p = sigmoid(self.bias + sum(w * x for w, x in zip(self.weights, xi)))
                err = p - yi
                grad_b += err
                for j in range(d):
                    grad_w[j] += err * xi[j]
                eps = 1e-12
                loss -= yi * math.log(p + eps) + (1 - yi) * math.log(1 - p + eps)
            self.loss_history.append(loss / n)
            for j in range(d):
                grad = grad_w[j] / n + self.l2 * self.weights[j] / n
                self.weights[j] -= self.learning_rate * grad
            self.bias -= self.learning_rate * grad_b / n
        return self

    def predict_proba(self, X: list[list[float]]) -> list[float]:
        return [sigmoid(self.bias + sum(w * x for w, x in zip(self.weights, xi)))
                for xi in X]


class GaussianNaiveBayes:
    """Gaussian naive Bayes baseline (per-class mean/variance per feature)."""

    def __init__(self, var_smoothing: float = 1e-9) -> None:
        self.var_smoothing = var_smoothing
        self.classes: list[int] = []
        self.priors: dict[int, float] = {}
        self.means: dict[int, list[float]] = {}
        self.vars: dict[int, list[float]] = {}

    def fit(self, X: list[list[float]], y: list[int]) -> "GaussianNaiveBayes":
        self.classes = sorted(set(y))
        d = len(X[0])
        for cls in self.classes:
            rows = [xi for xi, yi in zip(X, y) if yi == cls]
            self.priors[cls] = len(rows) / len(X)
            self.means[cls] = [sum(r[j] for r in rows) / len(rows) for j in range(d)]
            self.vars[cls] = [
                sum((r[j] - self.means[cls][j]) ** 2 for r in rows) / len(rows)
                + self.var_smoothing for j in range(d)]
        return self

    def _log_posterior(self, xi: list[float], cls: int) -> float:
        total = math.log(self.priors[cls])
        for j, x in enumerate(xi):
            var = self.vars[cls][j]
            total += -0.5 * (math.log(2 * math.pi * var)
                             + (x - self.means[cls][j]) ** 2 / var)
        return total

    def predict_proba(self, X: list[list[float]]) -> list[float]:
        """Probability of the positive class (label 1)."""
        out = []
        for xi in X:
            log1 = self._log_posterior(xi, 1)
            log0 = self._log_posterior(xi, 0)
            out.append(sigmoid(log1 - log0))
        return out


# ---------------------------------------------------------------- metrics
def confusion_matrix(y_true: list[int], y_pred: list[int]) -> dict:
    return {
        "tp": sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 1),
        "fp": sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 1),
        "tn": sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 0),
        "fn": sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 0),
    }


def classification_metrics(y_true: list[int], probabilities: list[float],
                           threshold: float = 0.5) -> dict:
    y_pred = [1 if p >= threshold else 0 for p in probabilities]
    cm = confusion_matrix(y_true, y_pred)
    tp, fp, tn, fn = cm["tp"], cm["fp"], cm["tn"], cm["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": threshold,
        "accuracy": (tp + tn) / len(y_true) if y_true else 0.0,
        "precision": precision, "recall": recall,
        "specificity": specificity, "f1": f1,
        "confusion_matrix": cm,
        "roc_auc": roc_auc(y_true, probabilities),
    }


def roc_auc(y_true: list[int], probabilities: list[float]) -> float:
    """ROC-AUC via average ranks (Mann-Whitney U); ties handled correctly."""
    positives = sum(y_true)
    negatives = len(y_true) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("ROC-AUC needs both classes present")
    order = sorted(range(len(probabilities)), key=lambda i: probabilities[i])
    ranks = [0.0] * len(probabilities)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and probabilities[order[j + 1]] == probabilities[order[i]]:
            j += 1
        average_rank = (i + j) / 2.0 + 1.0  # 1-based
        for k in range(i, j + 1):
            ranks[order[k]] = average_rank
        i = j + 1
    rank_sum_pos = sum(r for r, y in zip(ranks, y_true) if y == 1)
    return (rank_sum_pos - positives * (positives + 1) / 2.0) / (positives * negatives)


def roc_curve(y_true: list[int], probabilities: list[float],
              points: int = 41) -> list[dict]:
    curve = []
    for step in range(points):
        threshold = 1.0 - step / (points - 1)
        m = classification_metrics(y_true, probabilities, threshold)
        curve.append({"threshold": round(threshold, 4),
                      "tpr": m["recall"], "fpr": 1.0 - m["specificity"]})
    return curve


def threshold_sweep(y_true: list[int], probabilities: list[float],
                    thresholds=None) -> list[dict]:
    thresholds = thresholds or [round(0.1 * i, 2) for i in range(1, 10)]
    rows = []
    for t in thresholds:
        m = classification_metrics(y_true, probabilities, t)
        rows.append({k: m[k] for k in
                     ("threshold", "accuracy", "precision", "recall", "f1")})
    return rows


def risk_segment(probability: float) -> str:
    if probability >= 0.60:
        return "High"
    if probability >= 0.30:
        return "Medium"
    return "Low"
