import numpy as np
import pytest

from churn.evaluation import (
    CampaignAssumptions,
    best_f1_threshold,
    bootstrap_metric,
    campaign_value,
    classification_metrics,
    lift_table,
    paired_bootstrap_difference,
)
from sklearn.metrics import roc_auc_score

Y = np.array([1, 1, 0, 0, 1, 0, 0, 0, 1, 0])
PROBA = np.array([0.9, 0.8, 0.7, 0.2, 0.6, 0.1, 0.3, 0.05, 0.4, 0.15])


def test_classification_metrics_confusion_counts():
    m = classification_metrics(Y, PROBA, threshold=0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (3, 1, 1, 5)
    assert m["precision"] == pytest.approx(0.75)
    assert m["recall"] == pytest.approx(0.75)


def test_best_f1_threshold_is_within_range():
    t = best_f1_threshold(Y, PROBA)
    assert 0.05 <= t <= 0.95


def test_bootstrap_interval_contains_point_estimate():
    point, low, high = bootstrap_metric(Y, PROBA, roc_auc_score, n_boot=300)
    assert low <= point <= high


def test_paired_bootstrap_of_identical_models_is_zero():
    result = paired_bootstrap_difference(Y, PROBA, PROBA, roc_auc_score, n_boot=200)
    assert result["difference"] == 0
    assert result["ci_low"] == result["ci_high"] == 0


def test_campaign_value_counts_costs_and_savings():
    assumptions = CampaignAssumptions(offer_cost=10, success_rate=0.5, horizon_months=12)
    target = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=bool)  # one churner, one non-churner
    charges = np.full(10, 100.0)
    value = campaign_value(Y, target, charges, assumptions)
    assert value["campaign_cost"] == 20
    assert value["expected_revenue_saved"] == pytest.approx(0.5 * 12 * 100)
    assert value["net_value"] == pytest.approx(600 - 20)


def test_lift_table_captures_all_churners():
    table = lift_table(Y, PROBA, n_bins=5)
    assert table["customers"].sum() == len(Y)
    assert table["cum_share_of_churners"].iloc[-1] == pytest.approx(1.0)
