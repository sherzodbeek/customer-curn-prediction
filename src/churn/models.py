"""Candidate models, their hyper-parameter search spaces and the tuning routine."""

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from churn import config
from churn.features import SELECTED_FEATURES, FeatureEngineer, build_preprocessor

# Metrics recorded during cross-validation. PR-AUC (average precision) picks
# the final hyper-parameters: with only about 27% churners it measures how
# well a model ranks the minority class better than ROC-AUC or accuracy do.
CV_SCORING = {"pr_auc": "average_precision", "roc_auc": "roc_auc"}
REFIT_METRIC = "pr_auc"


def cv_splitter(n_splits: int = config.CV_FOLDS, random_state: int = config.RANDOM_STATE) -> StratifiedKFold:
    """Stratified folds, so each fold keeps the overall churn rate."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def build_pipeline(
    estimator,
    scale_numeric: bool = True,
    sampler=None,
    collapse_addons: bool = True,
    extra_features: Sequence[str] = SELECTED_FEATURES,
    exclude: Sequence[str] = (),
):
    """Chain feature engineering, encoding/scaling, an optional resampler and the model.

    A resampler such as SMOTE needs an imbalanced-learn pipeline. That
    pipeline resamples only while fitting, so synthetic rows are made from
    the training folds and are never scored.
    """
    engineer = FeatureEngineer(collapse_addons=collapse_addons, extra_features=extra_features, exclude=exclude)
    steps = [
        ("features", engineer),
        ("preprocess", build_preprocessor(engineer.feature_groups(), scale_numeric=scale_numeric)),
    ]
    if sampler is not None:
        return ImbPipeline([*steps, ("sampler", sampler), ("model", estimator)])
    return Pipeline([*steps, ("model", estimator)])


class ContractRuleBaseline(ClassifierMixin, BaseEstimator):
    """A business rule of thumb used as a baseline: predicted risk = churn rate of the customer's contract type.

    It uses one feature and no learning beyond three group means. A real
    model has to beat it to be worth deploying.
    """

    def fit(self, X: pd.DataFrame, y):
        y = pd.Series(np.asarray(y), index=X.index)
        self.rates_ = y.groupby(X["Contract"]).mean().to_dict()
        self.prior_ = float(y.mean())
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        risk = X["Contract"].map(self.rates_).fillna(self.prior_).to_numpy(dtype=float)
        return np.column_stack([1 - risk, risk])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


@dataclass
class ModelSpec:
    """A candidate model: how to build it, what to tune and why it is included."""

    name: str
    estimator: BaseEstimator
    param_grid: dict
    rationale: str
    scale_numeric: bool = True
    search: str = "grid"  # "grid" or "random"
    n_iter: int = 30  # only used by randomised search
    interpretable: bool = False
    # SVC has no predict_proba; the final model is wrapped in Platt scaling.
    needs_calibration: bool = False
    tags: list[str] = field(default_factory=list)


def model_specs(random_state: int = config.RANDOM_STATE) -> list[ModelSpec]:
    """The seven models compared in the project."""
    return [
        ModelSpec(
            name="Logistic Regression",
            estimator=LogisticRegression(solver="saga", max_iter=5000, random_state=random_state),
            param_grid={
                # alpha = 1/C is the regularisation strength (scikit-learn >= 1.10).
                "model__alpha": np.logspace(-2, 2, 9),
                # 0 = ridge (L2), 1 = lasso (L1), 0.5 = elastic net.
                "model__l1_ratio": [0.0, 0.5, 1.0],
            },
            rationale=(
                "Models the log-odds of churn as a linear function of the features. Each coefficient "
                "turns into an odds ratio, so the model explains itself. The elastic-net penalty "
                "shrinks the coefficients of correlated features (tenure, TotalCharges) and can drop "
                "redundant ones."
            ),
            interpretable=True,
        ),
        ModelSpec(
            name="Decision Tree",
            estimator=DecisionTreeClassifier(random_state=random_state),
            param_grid={
                "model__max_depth": [3, 4, 5, 6, 8, 10],
                "model__min_samples_leaf": [10, 25, 50, 100],
                "model__criterion": ["gini", "entropy"],
            },
            rationale=(
                "Splits customers into if-then segments that a retention team can read directly, and "
                "finds interactions (e.g. fibre AND month-to-month) without being told. A single tree "
                "has high variance, so depth and leaf size are tuned to stop it overfitting."
            ),
            scale_numeric=False,
            interpretable=True,
        ),
        ModelSpec(
            name="Random Forest",
            estimator=RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=random_state),
            param_grid={
                "model__max_depth": [None, 6, 8, 10, 15],
                "model__min_samples_leaf": [1, 5, 10, 20, 40],
                "model__max_features": ["sqrt", 0.3, 0.5],
            },
            rationale=(
                "Averages many de-correlated trees grown on bootstrap samples (bagging). This keeps "
                "the tree's ability to model interactions but greatly reduces its variance."
            ),
            scale_numeric=False,
            search="random",
            n_iter=25,
        ),
        ModelSpec(
            name="Gradient Boosting",
            estimator=HistGradientBoostingClassifier(random_state=random_state),
            param_grid={
                "model__learning_rate": [0.02, 0.05, 0.1],
                "model__max_iter": [100, 200, 400],
                "model__max_leaf_nodes": [7, 15, 31],
                "model__min_samples_leaf": [20, 50, 100],
                "model__l2_regularization": [0.0, 0.1, 1.0],
            },
            rationale=(
                "Builds shallow trees one after another, each correcting the errors of the previous "
                "ones (boosting reduces bias). Usually the strongest model on tabular data; the "
                "learning rate, tree size and L2 penalty control overfitting."
            ),
            scale_numeric=False,
            search="random",
            n_iter=30,
        ),
        ModelSpec(
            name="SVM (RBF)",
            estimator=SVC(kernel="rbf", random_state=random_state),
            param_grid={
                "model__C": [0.1, 0.3, 1.0, 3.0],
                "model__gamma": ["scale", 0.003, 0.01, 0.03],
            },
            rationale=(
                "Finds the maximum-margin boundary in a kernel-induced feature space, so it can "
                "learn non-linear boundaries. C trades margin width against training errors and gamma "
                "sets how far each support vector's influence reaches. Probabilities come from Platt "
                "scaling."
            ),
            needs_calibration=True,
        ),
        ModelSpec(
            name="k-Nearest Neighbours",
            estimator=KNeighborsClassifier(),
            param_grid={
                "model__n_neighbors": [11, 21, 31, 51, 75, 101],
                "model__weights": ["uniform", "distance"],
                "model__p": [1, 2],
            },
            rationale=(
                "Estimates churn risk as the churn rate among the k most similar customers. It is "
                "non-parametric and makes no assumption about the shape of the boundary, but it "
                "suffers when there are many features. k sets the bias-variance trade-off."
            ),
        ),
        ModelSpec(
            name="Naive Bayes",
            estimator=GaussianNB(),
            param_grid={"model__var_smoothing": np.logspace(-11, -1, 11)},
            rationale=(
                "A generative baseline that assumes features are independent given the class. The "
                "assumption is clearly false here (e.g. fibre and monthly charges), which typically "
                "gives over-confident probabilities but still reasonable rankings."
            ),
        ),
    ]


def baseline_models() -> dict[str, BaseEstimator]:
    """Reference points every real model must beat."""
    return {
        "Baseline: majority class": DummyClassifier(strategy="prior"),
        "Baseline: contract-type rule": ContractRuleBaseline(),
    }


def tune(spec: ModelSpec, X: pd.DataFrame, y: pd.Series, cv=None, n_jobs: int = -1):
    """Cross-validated hyper-parameter search for one model on the training data."""
    cv = cv if cv is not None else cv_splitter()
    pipeline = build_pipeline(clone(spec.estimator), scale_numeric=spec.scale_numeric)
    common = dict(scoring=CV_SCORING, refit=REFIT_METRIC, cv=cv, n_jobs=n_jobs, return_train_score=True)
    if spec.search == "random":
        search = RandomizedSearchCV(
            pipeline, spec.param_grid, n_iter=spec.n_iter, random_state=config.RANDOM_STATE, **common
        )
    elif spec.search == "grid":
        search = GridSearchCV(pipeline, spec.param_grid, **common)
    else:
        raise ValueError(f"Unknown search type '{spec.search}' for {spec.name}")
    return search.fit(X, y)


def final_estimator(spec: ModelSpec, search) -> Pipeline:
    """An unfitted copy of the best pipeline, wrapped in a probability calibrator if the model needs one."""
    best = clone(search.best_estimator_)
    if spec.needs_calibration:
        best.set_params(model=CalibratedClassifierCV(best.named_steps["model"], ensemble=False, cv=5))
    return best


def search_summary(spec: ModelSpec, search) -> dict:
    """Best hyper-parameters and their cross-validated scores, as one table row."""
    i = search.best_index_
    res = search.cv_results_
    params = {k.removeprefix("model__"): v for k, v in search.best_params_.items()}
    return {
        "model": spec.name,
        "cv_pr_auc_mean": res["mean_test_pr_auc"][i],
        "cv_pr_auc_std": res["std_test_pr_auc"][i],
        "cv_roc_auc_mean": res["mean_test_roc_auc"][i],
        "cv_roc_auc_std": res["std_test_roc_auc"][i],
        "train_pr_auc_mean": res["mean_train_pr_auc"][i],
        "n_candidates": len(res["params"]),
        "best_params": ", ".join(f"{k}={_fmt(v)}" for k, v in params.items()),
    }


def _fmt(value) -> str:
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)
