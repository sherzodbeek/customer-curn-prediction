"""Model interpretation: logistic-regression coefficients, a statsmodels inference model and per-customer explanations."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.pipeline import Pipeline
from statsmodels.stats.outliers_influence import variance_inflation_factor

from churn import config
from churn.features import FeatureEngineer

# Reference levels for the inference model: the lowest-risk group of each
# multi-level variable, so every odds ratio reads "how many times higher
# the odds of churn are than in the safest group".
REFERENCE_LEVELS = {
    "Contract": "Two year",
    "InternetService": "DSL",
    "PaymentMethod": "Credit card (automatic)",
}


def logistic_coefficients(pipeline: Pipeline) -> pd.DataFrame:
    """Coefficients of a fitted logistic-regression pipeline, with odds ratios.

    Numeric features are standardised, so their odds ratio is per one
    standard deviation. Binary and one-hot features are 0/1, so their odds
    ratio compares having the attribute with not having it.
    """
    model = pipeline.named_steps["model"]
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    coefs = pd.DataFrame({"feature": names, "coefficient": model.coef_.ravel()})
    coefs["odds_ratio"] = np.exp(coefs["coefficient"])
    coefs["abs_coefficient"] = coefs["coefficient"].abs()
    return coefs.sort_values("abs_coefficient", ascending=False).reset_index(drop=True)


def inference_design(df: pd.DataFrame) -> pd.DataFrame:
    """Design matrix for the statistical (inference) logistic regression.

    It differs from the prediction pipeline in two ways, for the sake of
    clean, non-collinear estimates:

    * ``MonthlyCharges`` and ``TotalCharges`` are left out. The monthly bill
      is almost entirely determined by the services a customer has
      (R^2 = 0.999 in this data), and TotalCharges is roughly tenure x
      MonthlyCharges. Keeping them would make every service coefficient
      unidentifiable (VIF > 100).
    * Tenure enters as ``tenure_years_log`` = log(1 + tenure in years), so
      its coefficient reads as the effect of a multiplicative change in
      tenure.
    """
    engineer = FeatureEngineer(extra_features=())
    X = engineer.fit_transform(df[config.FEATURE_COLUMNS])
    design = pd.DataFrame(index=X.index)
    design["tenure_years_log"] = np.log1p(X["tenure"] / 12)
    for column in config.BINARY_COLUMNS:
        positive = "Male" if column == "gender" else "Yes"
        design[f"{column}_{positive}"] = (X[column] == positive).astype(float)
    for column in config.ADDON_COLUMNS:
        design[column] = X[column].astype(float)
    for column, reference in REFERENCE_LEVELS.items():
        levels = sorted(set(X[column]) - {reference})
        for level in levels:
            design[f"{column}_{level}"] = (X[column] == level).astype(float)
    return design


def variance_inflation(design: pd.DataFrame) -> pd.DataFrame:
    """Variance inflation factor of each column (computed with an intercept)."""
    with_const = sm.add_constant(design, has_constant="add")
    values = [variance_inflation_factor(with_const.to_numpy(), i) for i in range(1, with_const.shape[1])]
    return pd.DataFrame({"feature": design.columns, "vif": values}).sort_values("vif", ascending=False)


def fit_inference_model(df: pd.DataFrame):
    """Unpenalised logistic regression (statsmodels) on the training data, for p-values and confidence intervals."""
    design = sm.add_constant(inference_design(df), has_constant="add")
    return sm.Logit(df[config.TARGET].astype(float), design).fit(disp=False)


def odds_ratio_table(result) -> pd.DataFrame:
    """Odds ratios with 95% Wald confidence intervals and p-values from a fitted statsmodels Logit."""
    ci = result.conf_int()
    table = pd.DataFrame(
        {
            "coefficient": result.params,
            "odds_ratio": np.exp(result.params),
            "ci_low": np.exp(ci[0]),
            "ci_high": np.exp(ci[1]),
            "p_value": result.pvalues,
        }
    ).drop(index="const")
    return table.sort_values("odds_ratio", ascending=False)


def transformed_feature_means(pipeline: Pipeline, X_train: pd.DataFrame) -> pd.Series:
    """Training-set mean of every model input after preprocessing: the "average customer" for ``explain_customer``."""
    return pipeline[:-1].transform(X_train).mean()


def explain_customer(pipeline: Pipeline, customer: pd.DataFrame, feature_means: pd.Series, top: int = 6) -> pd.DataFrame:
    """Why the logistic-regression model scores one customer as it does.

    For a linear model the log-odds is exactly the intercept plus
    coefficient x feature value. Each feature's contribution is measured
    against the average training customer (``feature_means``, from
    ``transformed_feature_means``). A positive number means the feature
    pushes this customer's risk above average.
    """
    if len(customer) != 1:
        raise ValueError(f"explain_customer expects one row, got {len(customer)}")
    model = pipeline.named_steps["model"]
    transformed = pipeline[:-1].transform(customer).iloc[0]
    if list(transformed.index) != list(feature_means.index):
        raise ValueError("feature_means does not match the pipeline's features; recompute it with transformed_feature_means")
    contributions = model.coef_.ravel() * (transformed.to_numpy() - feature_means.to_numpy())
    table = pd.DataFrame({"feature": transformed.index, "value": transformed.to_numpy(), "contribution": contributions})
    table = table[table["contribution"].abs() > 1e-9]
    order = table["contribution"].abs().sort_values(ascending=False).index
    return table.loc[order].head(top).reset_index(drop=True)


# Plain-English names for model inputs, used in charts and the demo app.
READABLE_NAMES = {
    "Contract": "Contract",
    "Contract_Month-to-month": "Month-to-month contract",
    "Contract_One year": "One-year contract",
    "Contract_Two year": "Two-year contract",
    "InternetService": "Internet service",
    "InternetService_DSL": "DSL internet",
    "InternetService_Fiber optic": "Fibre-optic internet",
    "InternetService_No": "No internet service",
    "PaymentMethod": "Payment method",
    "PaymentMethod_Electronic check": "Pays by electronic check",
    "PaymentMethod_Mailed check": "Pays by mailed check",
    "PaymentMethod_Bank transfer (automatic)": "Bank-transfer autopay",
    "PaymentMethod_Credit card (automatic)": "Credit-card autopay",
    "tenure": "Tenure (months)",
    "tenure_years_log": "log(1 + tenure in years)",
    "log_tenure": "log(1 + tenure)",
    "log_total_charges": "log(1 + total charges)",
    "MonthlyCharges": "Monthly charges",
    "TotalCharges": "Total charges",
    "gender": "Gender",
    "gender_Male": "Male",
    "SeniorCitizen": "Senior citizen",
    "SeniorCitizen_Yes": "Senior citizen",
    "Partner": "Partner",
    "Partner_Yes": "Has a partner",
    "Dependents": "Dependents",
    "Dependents_Yes": "Has dependents",
    "PhoneService": "Phone service",
    "PhoneService_Yes": "Phone service",
    "PaperlessBilling": "Paperless billing",
    "PaperlessBilling_Yes": "Paperless billing",
    "MultipleLines": "Multiple lines",
    "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection",
    "TechSupport": "Tech support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies",
}


def readable(name: str) -> str:
    """Plain-English label for a feature name (unchanged if unknown)."""
    return READABLE_NAMES.get(name, name)
