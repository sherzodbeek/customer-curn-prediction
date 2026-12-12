"""Feature engineering and the preprocessing pipeline.

Everything here sits inside a scikit-learn ``Pipeline``. The scaler and
encoders are therefore fitted only on the training data (or on the training
folds during cross-validation), so nothing about the test set leaks into
training.
"""

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn import config


def _avg_monthly_charge(X: pd.DataFrame) -> pd.Series:
    """TotalCharges / tenure; for brand-new customers (tenure 0) the current bill."""
    has_history = X["tenure"] > 0
    return (X["TotalCharges"] / X["tenure"].where(has_history, 1)).where(has_history, X["MonthlyCharges"])


# Candidate engineered features: name -> (encoding group, builder).
# Builders get the cleaned raw columns and work row by row, so no
# information is shared between customers.
CANDIDATE_FEATURES: dict[str, tuple[str, Callable[[pd.DataFrame], pd.Series]]] = {
    # Churn risk falls steeply over the first months and then levels off.
    # A log puts the early months on a wider scale, which a linear
    # (log-odds) model can use.
    "log_tenure": ("numeric", lambda X: np.log1p(X["tenure"])),
    # TotalCharges is strongly right-skewed (most customers are recent).
    "log_total_charges": ("numeric", lambda X: np.log1p(X["TotalCharges"])),
    # Current bill minus the historical average; > 0 means the bill went up.
    "charge_increase": ("numeric", lambda X: X["MonthlyCharges"] - _avg_monthly_charge(X)),
    # How many services the customer has: phone, internet and each add-on.
    "num_services": (
        "numeric",
        lambda X: (X["PhoneService"] == "Yes").astype(int)
        + (X["InternetService"] != "No").astype(int)
        + (X[config.ADDON_COLUMNS] == "Yes").sum(axis=1),
    ),
    # Bill paid automatically (bank transfer or credit card).
    "auto_payment": ("zero_one", lambda X: X["PaymentMethod"].str.contains("automatic", regex=False).astype(int)),
    # In the first six months of tenure.
    "new_customer": ("zero_one", lambda X: (X["tenure"] <= 6).astype(int)),
    # Interaction seen in the EDA: fibre optic on a month-to-month contract.
    "fiber_month_to_month": (
        "zero_one",
        lambda X: ((X["InternetService"] == "Fiber optic") & (X["Contract"] == "Month-to-month")).astype(int),
    ),
}

# Kept in the final model after the cross-validated ablation in the
# notebook: only the two log transforms improved CV PR-AUC.
SELECTED_FEATURES = ("log_tenure", "log_total_charges")


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Rule-based feature construction, applied to each customer separately.

    The transformer learns nothing from the data, so it cannot leak
    information.

    Parameters
    ----------
    collapse_addons:
        Recode the seven add-on columns to 1 (has the service) / 0 (does not).
        In the raw data "No internet service" appears in six columns and
        "No phone service" in one, which only repeats InternetService and
        PhoneService. One-hot encoding those values would create seven
        duplicated, perfectly collinear columns.
    extra_features:
        Names from ``CANDIDATE_FEATURES`` to add.
    exclude:
        Raw columns to leave out of the model, e.g. demographic attributes in
        the fairness analysis. Engineered features are still built from the
        full raw data.
    """

    def __init__(
        self,
        collapse_addons: bool = True,
        extra_features: Sequence[str] = SELECTED_FEATURES,
        exclude: Sequence[str] = (),
    ):
        self.collapse_addons = collapse_addons
        self.extra_features = extra_features
        self.exclude = exclude

    def fit(self, X: pd.DataFrame, y=None):
        missing = set(config.FEATURE_COLUMNS) - set(X.columns)
        if missing:
            raise ValueError(f"FeatureEngineer input is missing columns: {sorted(missing)}")
        unknown = set(self.extra_features) - set(CANDIDATE_FEATURES)
        if unknown:
            raise ValueError(f"Unknown engineered features: {sorted(unknown)}; choose from {sorted(CANDIDATE_FEATURES)}")
        not_features = set(self.exclude) - set(config.FEATURE_COLUMNS)
        if not_features:
            raise ValueError(f"Cannot exclude {sorted(not_features)}: not raw feature columns")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        raw = X[config.FEATURE_COLUMNS]
        out = raw.copy()
        for name in self.extra_features:
            out[name] = CANDIDATE_FEATURES[name][1](raw)
        if self.collapse_addons:
            for column in config.ADDON_COLUMNS:
                out[column] = (raw[column] == "Yes").astype(int)
        return out.drop(columns=list(self.exclude))

    def feature_groups(self) -> dict[str, list[str]]:
        """Column names produced by ``transform``, grouped by how they get encoded."""
        groups = {
            "numeric": list(config.NUMERIC_COLUMNS),
            "yes_no": list(config.BINARY_COLUMNS),
            "zero_one": list(config.ADDON_COLUMNS) if self.collapse_addons else [],
            "multiclass": list(config.MULTICLASS_COLUMNS) + ([] if self.collapse_addons else config.ADDON_COLUMNS),
        }
        for name in self.extra_features:
            groups[CANDIDATE_FEATURES[name][0]].append(name)
        return {kind: [c for c in columns if c not in self.exclude] for kind, columns in groups.items()}


def build_preprocessor(feature_groups: dict[str, list[str]], scale_numeric: bool = True) -> ColumnTransformer:
    """Encode categories and (optionally) standardise the numeric columns.

    * Numeric columns are standardised (mean 0, SD 1) for models that depend
      on distances or on the size of coefficients (logistic regression, SVM,
      k-NN). Tree models do not need it and get the raw values.
    * Yes/No columns become a single 0/1 column (``drop="if_binary"``).
    * Columns with three or more categories are one-hot encoded with every
      level kept, so each level has its own coefficient or split. Logistic
      regression is regularised, so the redundant dummy is not a problem.
      ``handle_unknown="ignore"`` means a category not seen in training is
      encoded as all zeros instead of raising an error at prediction time.
    """
    numeric_step = StandardScaler() if scale_numeric else "passthrough"
    transformers = [
        ("num", numeric_step, feature_groups["numeric"]),
        ("yes_no", OneHotEncoder(drop="if_binary", sparse_output=False, dtype=float), feature_groups["yes_no"]),
        ("multi", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=float), feature_groups["multiclass"]),
    ]
    if feature_groups["zero_one"]:
        transformers.append(("zero_one", "passthrough", feature_groups["zero_one"]))
    return ColumnTransformer(transformers, verbose_feature_names_out=False).set_output(transform="pandas")
