"""Project-wide constants: paths, random seed and column groups."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw"
DATA_FILE = DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
MODELS_DIR = RESULTS_DIR / "models"

KAGGLE_DATASET = "blastchar/telco-customer-churn"

# One seed for every random step (split, CV folds, models) so runs are reproducible.
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

ID_COLUMN = "customerID"
TARGET = "Churn"

# Raw numeric columns.
NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]

# Yes/No columns describing the customer and the account.
BINARY_COLUMNS = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]

# Add-on services. Besides Yes/No they contain "No internet service" or
# "No phone service", which only repeat what InternetService/PhoneService say.
ADDON_COLUMNS = [
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

# Columns with more than two real categories.
MULTICLASS_COLUMNS = ["InternetService", "Contract", "PaymentMethod"]

CATEGORICAL_COLUMNS = BINARY_COLUMNS + ADDON_COLUMNS + MULTICLASS_COLUMNS
FEATURE_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
