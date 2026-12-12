"""Metrics, threshold selection, bootstrap confidence intervals and the retention-campaign value model."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from churn import config


def classification_metrics(y_true, proba, threshold: float = 0.5) -> dict[str, float]:
    """Threshold-dependent and threshold-free metrics for one set of predictions."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    y_pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "f2": fbeta_score(y_true, y_pred, beta=2, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "brier": brier_score_loss(y_true, proba),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def best_f1_threshold(y_true, proba) -> float:
    """Threshold that maximises F1. Choose it on training (out-of-fold) predictions, never on the test set."""
    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    scores = [f1_score(y_true, (proba >= t).astype(int), zero_division=0) for t in thresholds]
    return float(thresholds[int(np.argmax(scores))])


def bootstrap_metric(
    y_true, proba, metric, n_boot: int = 2000, random_state: int = config.RANDOM_STATE
) -> tuple[float, float, float]:
    """Point estimate and 95% percentile bootstrap interval of a metric on a fixed test set."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    rng = np.random.default_rng(random_state)
    n = len(y_true)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y_true[idx].min() == y_true[idx].max():
            continue  # a resample with one class has no AUC
        stats.append(metric(y_true[idx], proba[idx]))
    low, high = np.percentile(stats, [2.5, 97.5])
    return float(metric(y_true, proba)), float(low), float(high)


def paired_bootstrap_difference(
    y_true, proba_a, proba_b, metric, n_boot: int = 2000, random_state: int = config.RANDOM_STATE
) -> dict[str, float]:
    """Compare two models on the same test customers.

    Every bootstrap resample scores both models on the same customers, so
    the interval reflects only the difference between the models and not
    the luck of the sample. ``p_value`` is the two-sided share of resamples
    on the "wrong" side of zero.
    """
    y_true = np.asarray(y_true)
    proba_a = np.asarray(proba_a)
    proba_b = np.asarray(proba_b)
    rng = np.random.default_rng(random_state)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y_true[idx].min() == y_true[idx].max():
            continue
        diffs.append(metric(y_true[idx], proba_a[idx]) - metric(y_true[idx], proba_b[idx]))
    diffs = np.asarray(diffs)
    low, high = np.percentile(diffs, [2.5, 97.5])
    p_value = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {
        "difference": float(metric(y_true, proba_a) - metric(y_true, proba_b)),
        "ci_low": float(low),
        "ci_high": float(high),
        "p_value": float(min(p_value, 1.0)),
    }


def lift_table(y_true, proba, n_bins: int = 10) -> pd.DataFrame:
    """Churn rate and cumulative share of churners captured by each risk decile (decile 1 = highest risk)."""
    frame = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(proba)})
    frame = frame.sort_values("p", ascending=False).reset_index(drop=True)
    frame["decile"] = np.arange(len(frame)) * n_bins // len(frame) + 1
    base_rate = frame["y"].mean()
    table = frame.groupby("decile").agg(
        customers=("y", "size"), churners=("y", "sum"), mean_risk=("p", "mean"), min_risk=("p", "min")
    )
    table["churn_rate"] = table["churners"] / table["customers"]
    table["lift"] = table["churn_rate"] / base_rate
    table["cum_share_of_churners"] = table["churners"].cumsum() / frame["y"].sum()
    table["cum_share_of_customers"] = table["customers"].cumsum() / len(frame)
    return table.reset_index()


@dataclass(frozen=True)
class CampaignAssumptions:
    """Assumed economics of a retention offer. These are illustrative numbers, not company data.

    * ``offer_cost``: cost of contacting one customer and giving them the
      incentive (discount, free add-on, agent time).
    * ``success_rate``: share of customers who would have churned but stay
      because of the offer.
    * ``horizon_months``: months of revenue counted as saved when a churner
      is kept.
    """

    offer_cost: float = 50.0
    success_rate: float = 0.30
    horizon_months: int = 12


def campaign_value(y_true, target_mask, monthly_charges, assumptions: CampaignAssumptions = CampaignAssumptions()) -> dict:
    """Net value of contacting the customers in ``target_mask``, compared with doing nothing.

    * Targeted churner (TP): an expected ``success_rate * horizon_months *
      MonthlyCharges`` of revenue is saved, minus the offer cost.
    * Targeted non-churner (FP): the offer cost is spent on a customer who
      would have stayed anyway.
    * Customers not targeted (FN, TN): no cost and no change from doing
      nothing.
    """
    y_true = np.asarray(y_true).astype(bool)
    target_mask = np.asarray(target_mask).astype(bool)
    monthly_charges = np.asarray(monthly_charges, dtype=float)
    saved_revenue = (
        assumptions.success_rate * assumptions.horizon_months * monthly_charges[target_mask & y_true]
    ).sum()
    cost = assumptions.offer_cost * target_mask.sum()
    return {
        "customers_targeted": int(target_mask.sum()),
        "churners_reached": int((target_mask & y_true).sum()),
        "churners_total": int(y_true.sum()),
        "campaign_cost": float(cost),
        "expected_revenue_saved": float(saved_revenue),
        "net_value": float(saved_revenue - cost),
    }


def profit_curve(y_true, proba, monthly_charges, assumptions: CampaignAssumptions = CampaignAssumptions()) -> pd.DataFrame:
    """Campaign net value for every decision threshold from 0.01 to 0.99."""
    rows = []
    for threshold in np.round(np.arange(0.01, 0.991, 0.01), 2):
        value = campaign_value(y_true, np.asarray(proba) >= threshold, monthly_charges, assumptions)
        rows.append({"threshold": threshold, **value})
    return pd.DataFrame(rows)


def best_profit_threshold(y_true, proba, monthly_charges, assumptions: CampaignAssumptions = CampaignAssumptions()) -> float:
    """Threshold with the highest campaign net value. Choose it on training (out-of-fold) predictions."""
    curve = profit_curve(y_true, proba, monthly_charges, assumptions)
    return float(curve.loc[curve["net_value"].idxmax(), "threshold"])
