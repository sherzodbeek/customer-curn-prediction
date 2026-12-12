"""Download the Telco Customer Churn dataset from Kaggle into data/raw/.

Usage:
    python scripts/download_data.py
"""

from churn import config
from churn.data import download_dataset, load_raw


def main() -> None:
    path = download_dataset()
    df = load_raw(path)
    print(f"Dataset ready at {path.relative_to(config.PROJECT_ROOT)}: {df.shape[0]} rows x {df.shape[1]} columns")


if __name__ == "__main__":
    main()
