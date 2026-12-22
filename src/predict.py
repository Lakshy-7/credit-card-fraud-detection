"""Predict fraud for new transactions using the best trained model.

Run:  python src/predict.py --input my_transactions.csv
The CSV needs the columns Time, V1 ... V28 and Amount.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd

import config
from src.data_preprocessing import DataError, validate_transactions


def load_best_model():
    info_path = config.MODELS_DIR / "best_model.json"
    if not info_path.is_file():
        raise DataError("No trained model found. Run: python src/train_models.py")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    return joblib.load(config.MODELS_DIR / info["file"]), info


def predict_transactions(pipeline, frame):
    """Return prediction and risk score for each transaction.

    The risk score (0-100) shows how suspicious the model finds a row.
    It is NOT a real-world probability, especially after under-sampling or SMOTE.
    """
    validate_transactions(frame, require_target=False)
    features = frame[config.FEATURES]
    if features.isna().any().any():
        raise DataError("Input has empty values. Fill every column.")
    if (features["Amount"] < 0).any():
        raise DataError("Amount cannot be negative.")

    predicted = pipeline.predict(features)
    if hasattr(pipeline, "predict_proba"):
        score = pipeline.predict_proba(features)[:, 1]
    else:  # SVM gives a distance from the boundary; squash it into 0-1
        score = 1 / (1 + np.exp(-pipeline.decision_function(features)))

    return pd.DataFrame({
        "Amount": features["Amount"].to_numpy(),
        "prediction": np.where(predicted == 1, "Fraud", "Legitimate"),
        "risk_score": np.round(score * 100, 2),
    })


def main():
    parser = argparse.ArgumentParser(description="Detect fraud in new transactions.")
    parser.add_argument("--input", required=True, help="CSV file with transactions")
    parser.add_argument("--output", default=str(config.RESULTS_DIR / "predictions.csv"))
    args = parser.parse_args()
    try:
        pipeline, info = load_best_model()
        frame = pd.read_csv(args.input)
        result = predict_transactions(pipeline, frame)
        result.to_csv(args.output, index=False)
    except (DataError, OSError, pd.errors.ParserError, pd.errors.EmptyDataError,
            UnicodeDecodeError) as error:
        sys.exit(f"ERROR: {error}")
    print(f"Model: {info['model_label']} ({info['approach_label']})")
    print(result.head(20).to_string(index=False))
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
