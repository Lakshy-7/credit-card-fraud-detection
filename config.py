"""Central settings for the project. Change values here, not inside the scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "creditcard.csv"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "visualizations"
README_PATH = ROOT / "README.md"
DATASET_URL = "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"
KAGGLE_DATASET_ID = "mlg-ulb/creditcardfraud"

TARGET = "Class"
PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
FEATURES = ["Time", *PCA_FEATURES, "Amount"]

RANDOM_STATE = 42
VALIDATION_SIZE = 0.20  # used to pick the best model
TEST_SIZE = 0.20        # used only to report final scores
QUICK_FRACTION = 0.20   # share of the data used by --quick

MODEL_NAMES = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "knn": "K-Nearest Neighbors",
    "svm": "Support Vector Machine",
    "ann": "Artificial Neural Network",
}
APPROACH_NAMES = {
    "original": "Original (imbalanced)",
    "undersampling": "Random Under-Sampling",
    "smote": "SMOTE",
}
