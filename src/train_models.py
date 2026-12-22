"""Train five models with three sampling approaches, then evaluate them.

Run:   python src/train_models.py
Quick: python src/train_models.py --quick
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC

import config
from src.data_preprocessing import DataError, build_preprocessor, load_splits
from src.evaluate_models import evaluate_saved_models


def build_model(name):
    """Return the list of pipeline steps for one algorithm."""
    seed = config.RANDOM_STATE
    if name == "logistic_regression":
        return [("model", LogisticRegression(max_iter=2000))]
    if name == "random_forest":
        return [("model", RandomForestClassifier(
            n_estimators=100, max_depth=12, n_jobs=-1, random_state=seed))]
    if name == "knn":
        return [("model", KNeighborsClassifier(n_neighbors=5, n_jobs=-1))]
    if name == "svm":
        # A full RBF SVM is far too slow for ~340,000 SMOTE rows.
        # Nystroem approximates the RBF kernel, then a linear SVM is trained on it.
        return [("kernel", Nystroem(gamma=0.02, n_components=300, random_state=seed)),
                ("model", LinearSVC(C=1.0, max_iter=5000, random_state=seed))]
    if name == "ann":
        return [("model", MLPClassifier(
            hidden_layer_sizes=(64, 32), batch_size=256, max_iter=60,
            early_stopping=True, n_iter_no_change=8, random_state=seed))]
    raise ValueError(f"Unknown model: {name}")


def build_pipeline(model_name, approach):
    """Preprocessing -> resampling (training only) -> model.

    imblearn's Pipeline runs the sampler only during fit(), never during prediction,
    so validation and test data are never resampled. This prevents data leakage.
    """
    samplers = {
        "original": None,
        "undersampling": RandomUnderSampler(random_state=config.RANDOM_STATE),
        "smote": SMOTE(random_state=config.RANDOM_STATE),
    }
    steps = [("preprocess", build_preprocessor())]
    if samplers[approach] is not None:
        steps.append(("sampler", samplers[approach]))
    return Pipeline(steps + build_model(model_name))


def train(model_names, approaches, quick=False):
    x_train, _, _, y_train, _, _ = load_splits(quick)
    config.MODELS_DIR.mkdir(exist_ok=True)
    # Remove files from earlier runs so old and new results are never mixed.
    for old_file in [*config.MODELS_DIR.glob("*.joblib"), *config.MODELS_DIR.glob("*.json")]:
        old_file.unlink()

    trained = []
    for approach in approaches:
        for name in model_names:
            label = f"{config.MODEL_NAMES[name]} | {config.APPROACH_NAMES[approach]}"
            print(f"Training {label} ...", flush=True)
            start = time.time()
            pipeline = build_pipeline(name, approach).fit(x_train, y_train)
            seconds = time.time() - start
            joblib.dump(pipeline, config.MODELS_DIR / f"{name}__{approach}.joblib", compress=3)
            trained.append({"model": name, "approach": approach,
                            "train_seconds": round(seconds, 1)})
            print(f"  done in {seconds:.1f}s")

    info = {"quick_mode": quick, "models": trained}
    (config.MODELS_DIR / "training_info.json").write_text(
        json.dumps(info, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Train fraud detection models.")
    parser.add_argument("--quick", action="store_true",
                        help="use 20%% of the data for a fast trial run")
    parser.add_argument("--models", nargs="+", choices=list(config.MODEL_NAMES),
                        default=list(config.MODEL_NAMES))
    parser.add_argument("--approaches", nargs="+", choices=list(config.APPROACH_NAMES),
                        default=list(config.APPROACH_NAMES))
    args = parser.parse_args()
    try:
        train(args.models, args.approaches, args.quick)
        evaluate_saved_models()
    except DataError as error:
        sys.exit(f"ERROR: {error}")


if __name__ == "__main__":
    main()
