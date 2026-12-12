import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from churn.data import clean, split_features_target
from churn.features import CANDIDATE_FEATURES, FeatureEngineer
from churn.models import ContractRuleBaseline, build_pipeline
from tests.test_data import make_raw


@pytest.fixture
def features() -> pd.DataFrame:
    X, _ = split_features_target(clean(make_raw()))
    return X


ALL_CANDIDATES = tuple(CANDIDATE_FEATURES)


def test_addons_collapse_to_zero_one(features):
    out = FeatureEngineer(extra_features=()).fit_transform(features)
    # "No internet service" and "No phone service" both become 0.
    assert out["OnlineSecurity"].tolist() == [0, 0, 0, 1]
    assert out["MultipleLines"].tolist() == [0, 0, 1, 1]


def test_default_features_are_the_log_transforms(features):
    out = FeatureEngineer().fit_transform(features)
    assert out["log_tenure"].tolist() == pytest.approx(np.log1p([1, 0, 34, 60]))
    assert out.loc[1, "log_total_charges"] == pytest.approx(0.0)
    assert "charge_increase" not in out.columns


def test_candidate_features(features):
    out = FeatureEngineer(extra_features=ALL_CANDIDATES).fit_transform(features)
    # Brand-new customer (tenure 0): average bill equals the current bill.
    assert out.loc[1, "charge_increase"] == pytest.approx(0.0)
    # 6000 / 60 = 100 average, current 105.50 -> bill went up by 5.50.
    assert out.loc[3, "charge_increase"] == pytest.approx(5.50)
    # Phone + fibre + 6 add-ons (MultipleLines, security, backup, protection, TV, movies).
    assert out.loc[3, "num_services"] == 8
    assert out["auto_payment"].tolist() == [0, 0, 1, 1]
    assert out["new_customer"].tolist() == [1, 1, 0, 0]
    assert out["fiber_month_to_month"].tolist() == [0, 1, 0, 0]


@pytest.mark.parametrize("collapse", [True, False])
def test_feature_groups_match_transform_output(features, collapse):
    engineer = FeatureEngineer(collapse_addons=collapse, extra_features=ALL_CANDIDATES)
    out = engineer.fit_transform(features)
    groups = engineer.feature_groups()
    assert sorted(sum(groups.values(), [])) == sorted(out.columns)


def test_fit_rejects_missing_columns(features):
    with pytest.raises(ValueError, match="missing columns"):
        FeatureEngineer().fit(features.drop(columns=["Contract"]))


def test_exclude_removes_columns_from_output_and_groups(features):
    engineer = FeatureEngineer(exclude=("gender", "SeniorCitizen"))
    out = engineer.fit_transform(features)
    assert "gender" not in out.columns and "SeniorCitizen" not in out.columns
    assert "gender" not in engineer.feature_groups()["yes_no"]
    _, y = split_features_target(clean(make_raw()))
    pipeline = build_pipeline(LogisticRegression(), exclude=("gender",)).fit(features, y)
    assert not any(name.startswith("gender") for name in pipeline.named_steps["preprocess"].get_feature_names_out())


def test_exclude_rejects_unknown_column(features):
    with pytest.raises(ValueError, match="Cannot exclude"):
        FeatureEngineer(exclude=("customerID",)).fit(features)


def test_fit_rejects_unknown_feature(features):
    with pytest.raises(ValueError, match="Unknown engineered features"):
        FeatureEngineer(extra_features=("shoe_size",)).fit(features)


def test_pipeline_scaler_uses_training_data_only(features):
    _, y = split_features_target(clean(make_raw()))
    pipeline = build_pipeline(LogisticRegression()).fit(features, y)
    scaler = pipeline.named_steps["preprocess"].named_transformers_["num"]
    assert scaler.mean_[0] == pytest.approx(features["tenure"].mean())


def test_pipeline_handles_unseen_category(features):
    _, y = split_features_target(clean(make_raw()))
    pipeline = build_pipeline(LogisticRegression()).fit(features, y)
    new_customer = features.iloc[[0]].copy()
    new_customer["PaymentMethod"] = "Crypto wallet"
    proba = pipeline.predict_proba(new_customer)
    assert proba.shape == (1, 2)
    assert np.isfinite(proba).all()


def test_contract_rule_baseline_uses_training_churn_rates(features):
    _, y = split_features_target(clean(make_raw()))
    baseline = ContractRuleBaseline().fit(features, y)
    risk = baseline.predict_proba(features)[:, 1]
    # Two month-to-month customers, one churned -> 0.5.
    assert risk[0] == pytest.approx(0.5)
    assert risk[2] == pytest.approx(0.0)
