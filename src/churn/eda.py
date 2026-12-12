"""Statistical summaries used in the exploratory analysis."""

import numpy as np
import pandas as pd
from scipy import stats

from churn import config


def churn_rate_by(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Customers, churners and churn rate for each level of a column, highest churn rate first."""
    table = df.groupby(column, observed=True)[config.TARGET].agg(customers="size", churners="sum")
    table["churn_rate"] = table["churners"] / table["customers"]
    table["share_of_customers"] = table["customers"] / len(df)
    return table.sort_values("churn_rate", ascending=False)


def cramers_v(confusion: np.ndarray) -> float:
    """Cramér's V effect size for a contingency table (0 = no association, 1 = perfect)."""
    chi2 = stats.chi2_contingency(confusion, correction=False)[0]
    n = confusion.sum()
    r, k = confusion.shape
    return float(np.sqrt(chi2 / (n * (min(r, k) - 1))))


def categorical_association(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Chi-square test of independence between each categorical column and churn.

    The p-value asks whether churn rates differ between the levels at all.
    With 7,000 customers even small differences come out significant, so
    columns are ranked by Cramér's V, which measures how strong the
    association is.
    """
    rows = []
    for column in columns:
        table = pd.crosstab(df[column], df[config.TARGET]).to_numpy()
        chi2, p_value, dof, _ = stats.chi2_contingency(table, correction=False)
        rows.append(
            {"feature": column, "chi2": chi2, "dof": dof, "p_value": p_value, "cramers_v": cramers_v(table)}
        )
    return pd.DataFrame(rows).sort_values("cramers_v", ascending=False).reset_index(drop=True)


def numeric_association(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Mann-Whitney U test comparing churners and non-churners on each numeric column.

    The test uses ranks, so it suits skewed variables such as TotalCharges
    and makes no normality assumption. The effect size is the rank-biserial
    correlation: positive means churners tend to have higher values.
    """
    churned = df[config.TARGET] == 1
    rows = []
    for column in columns:
        a = df.loc[churned, column]
        b = df.loc[~churned, column]
        u_stat, p_value = stats.mannwhitneyu(a, b, alternative="two-sided")
        rows.append(
            {
                "feature": column,
                "median_churned": a.median(),
                "median_stayed": b.median(),
                "u_statistic": u_stat,
                "p_value": p_value,
                "rank_biserial": 2 * u_stat / (len(a) * len(b)) - 1,
            }
        )
    return pd.DataFrame(rows)
