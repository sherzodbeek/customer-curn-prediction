import pandas as pd
import pytest

from churn import config
from churn.data import clean, split_features_target, train_test_split_stratified


def make_raw(**overrides) -> pd.DataFrame:
    """A tiny raw frame with the same columns and value formats as the Kaggle CSV."""
    rows = {
        "customerID": ["0001-A", "0002-B", "0003-C", "0004-D"],
        "gender": ["Female", "Male", "Male", "Female"],
        "SeniorCitizen": [0, 1, 0, 0],
        "Partner": ["Yes", "No", "No", "Yes"],
        "Dependents": ["No", "No", "Yes", "No"],
        "tenure": [1, 0, 34, 60],
        "PhoneService": ["No", "Yes", "Yes", "Yes"],
        "MultipleLines": ["No phone service", "No", "Yes", "Yes"],
        "InternetService": ["DSL", "Fiber optic", "No", "Fiber optic"],
        "OnlineSecurity": ["No", "No", "No internet service", "Yes"],
        "OnlineBackup": ["Yes", "No", "No internet service", "Yes"],
        "DeviceProtection": ["No", "No", "No internet service", "Yes"],
        "TechSupport": ["No", "No", "No internet service", "No"],
        "StreamingTV": ["No", "Yes", "No internet service", "Yes"],
        "StreamingMovies": ["No", "No", "No internet service", "Yes"],
        "Contract": ["Month-to-month", "Month-to-month", "Two year", "One year"],
        "PaperlessBilling": ["Yes", "Yes", "No", "No"],
        "PaymentMethod": [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        "MonthlyCharges": [29.85, 70.70, 20.00, 105.50],
        "TotalCharges": ["29.85", " ", "680.0", "6000.0"],
        "Churn": ["No", "Yes", "No", "Yes"],
    }
    rows.update(overrides)
    return pd.DataFrame(rows)


def test_clean_fills_blank_total_charges_with_zero_for_new_customers():
    cleaned = clean(make_raw())
    assert cleaned["TotalCharges"].dtype == float
    assert cleaned.loc[1, "TotalCharges"] == 0.0
    assert cleaned["TotalCharges"].isna().sum() == 0


def test_clean_rejects_blank_total_charges_for_existing_customers():
    raw = make_raw(TotalCharges=["29.85", "70.70", " ", "6000.0"])  # tenure 34 with a blank
    with pytest.raises(ValueError, match="tenure > 0"):
        clean(raw)


def test_clean_encodes_target_and_senior_flag():
    cleaned = clean(make_raw())
    assert cleaned["Churn"].tolist() == [0, 1, 0, 1]
    assert cleaned["SeniorCitizen"].tolist() == ["No", "Yes", "No", "No"]


def test_clean_does_not_modify_input():
    raw = make_raw()
    clean(raw)
    assert raw["TotalCharges"].tolist()[1] == " "


def test_split_features_target_drops_id_and_target():
    X, y = split_features_target(clean(make_raw()))
    assert config.ID_COLUMN not in X.columns
    assert config.TARGET not in X.columns
    assert len(X) == len(y) == 4


def test_stratified_split_keeps_churn_rate():
    df = pd.concat([clean(make_raw())] * 50, ignore_index=True)
    df["customerID"] = [f"id-{i}" for i in range(len(df))]
    train, test = train_test_split_stratified(df, test_size=0.2)
    assert len(test) == 40
    assert train["Churn"].mean() == pytest.approx(test["Churn"].mean())
    assert set(train["customerID"]).isdisjoint(test["customerID"])
