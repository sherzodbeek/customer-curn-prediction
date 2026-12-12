"""Download, load, clean and split the Telco Customer Churn dataset."""

import shutil
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from churn import config

EXPECTED_COLUMNS = [config.ID_COLUMN, *config.FEATURE_COLUMNS, config.TARGET]


def download_dataset(dest: Path = config.DATA_FILE) -> Path:
    """Download the CSV from Kaggle into ``dest`` (skipped if it already exists).

    Uses kagglehub, which downloads public datasets without an API token.
    """
    if dest.exists():
        return dest
    import kagglehub  # imported here so the rest of the package works offline

    try:
        download_dir = Path(kagglehub.dataset_download(config.KAGGLE_DATASET))
    except Exception as exc:
        raise RuntimeError(
            f"Could not download '{config.KAGGLE_DATASET}' from Kaggle ({exc}). "
            f"Download it by hand from https://www.kaggle.com/datasets/{config.KAGGLE_DATASET} "
            f"and save the CSV as {dest}."
        ) from exc

    source = download_dir / dest.name
    if not source.exists():
        raise FileNotFoundError(f"Expected {dest.name} in the Kaggle download at {download_dir}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dest)
    return dest


def load_raw(path: Path = config.DATA_FILE) -> pd.DataFrame:
    """Read the raw CSV and check it has the expected columns."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python scripts/download_data.py` first.")
    df = pd.read_csv(path)
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset at {path} is missing columns: {sorted(missing)}")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix types and the only missing values in the raw data.

    * ``TotalCharges`` is stored as text and is blank for 11 customers. All of
      them have ``tenure == 0``: they joined this month and have not been
      billed yet, so their total charges are 0. This is a rule applied to
      each row on its own, so it cannot leak information between the train
      and test sets.
    * ``SeniorCitizen`` is coded 0/1 while every other binary column uses
      Yes/No; it is recoded to Yes/No so all binary columns are encoded the
      same way.
    * ``Churn`` becomes the 0/1 target (1 = the customer left).
    """
    out = df.copy()
    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"].astype(str).str.strip(), errors="coerce")

    blank_total = out["TotalCharges"].isna()
    if (out.loc[blank_total, "tenure"] != 0).any():
        raise ValueError("Found blank TotalCharges for customers with tenure > 0; the zero-fill rule does not apply")
    out.loc[blank_total, "TotalCharges"] = 0.0

    out["SeniorCitizen"] = out["SeniorCitizen"].map({0: "No", 1: "Yes"})
    if out["SeniorCitizen"].isna().any():
        raise ValueError("SeniorCitizen contains values other than 0/1")

    out[config.TARGET] = out[config.TARGET].map({"No": 0, "Yes": 1})
    if out[config.TARGET].isna().any():
        raise ValueError("Churn contains values other than Yes/No")
    out[config.TARGET] = out[config.TARGET].astype(int)

    if out[config.ID_COLUMN].duplicated().any():
        raise ValueError("Duplicate customerID values found")
    return out


def load_clean(path: Path = config.DATA_FILE) -> pd.DataFrame:
    """Load the raw CSV and clean it."""
    return clean(load_raw(path))


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return the model inputs ``X`` (without the ID) and the target ``y``."""
    return df[config.FEATURE_COLUMNS].copy(), df[config.TARGET].copy()


def train_test_split_stratified(
    df: pd.DataFrame,
    test_size: float = config.TEST_SIZE,
    random_state: int = config.RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the cleaned data into train and test sets, keeping the churn rate equal in both."""
    train, test = train_test_split(
        df, test_size=test_size, stratify=df[config.TARGET], random_state=random_state
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)
