"""Evaluate the saved models and write tables, reports and charts.

Run:  python src/evaluate_models.py
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import matplotlib
if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score,
                             classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

import config
from src.data_preprocessing import DataError, load_splits


def fraud_scores(pipeline, features):
    """A score per row where higher means more suspicious."""
    if hasattr(pipeline, "predict_proba"):
        return pipeline.predict_proba(features)[:, 1]
    return pipeline.decision_function(features)


def compute_metrics(actual, predicted, scores):
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    return {
        "recall": recall_score(actual, predicted, zero_division=0),
        "precision": precision_score(actual, predicted, zero_division=0),
        "f1": f1_score(actual, predicted, zero_division=0),
        "pr_auc": average_precision_score(actual, scores),
        "roc_auc": roc_auc_score(actual, scores),
        "accuracy": accuracy_score(actual, predicted),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def plot_confusion_matrices(table):
    models = list(dict.fromkeys(table["model"]))
    approaches = list(dict.fromkeys(table["approach"]))
    figure, axes = plt.subplots(len(approaches), len(models), squeeze=False,
                                figsize=(3.4 * len(models), 3.2 * len(approaches)))
    for row, approach in enumerate(approaches):
        for col, model in enumerate(models):
            axis = axes[row][col]
            item = table[(table.model == model) & (table.approach == approach)].iloc[0]
            matrix = [[item.tn, item.fp], [item.fn, item.tp]]
            axis.imshow([[0.15, 0.05], [0.05, 0.15]], cmap="Blues", vmin=0, vmax=0.3)
            for i in range(2):
                for j in range(2):
                    axis.text(j, i, f"{int(matrix[i][j]):,}", ha="center", va="center")
            axis.set_xticks([0, 1], ["Legit", "Fraud"])
            axis.set_yticks([0, 1], ["Legit", "Fraud"])
            axis.set_xlabel("Predicted")
            axis.set_ylabel("Actual")
            axis.set_title(f"{model}\n{approach}", fontsize=8)
    figure.tight_layout()
    figure.savefig(config.FIGURES_DIR / "confusion_matrices.png", dpi=130)
    plt.close(figure)


def plot_comparison(table):
    for metric, title in [("recall", "Recall"), ("precision", "Precision"),
                          ("f1", "F1-score"), ("pr_auc", "PR-AUC")]:
        pivot = table.pivot(index="model", columns="approach", values=metric)
        axis = pivot.plot.bar(figsize=(10, 4.5), ylim=(0, 1), rot=15)
        axis.set_title(f"Fraud-class {title} on the test set")
        axis.set_xlabel("")
        plt.tight_layout()
        plt.savefig(config.FIGURES_DIR / f"comparison_{metric}.png", dpi=130)
        plt.close()


def to_markdown(table):
    lines = ["| Model | Approach | Recall | Precision | F1 | PR-AUC | ROC-AUC |",
             "|---|---|---|---|---|---|---|"]
    for r in table.itertuples():
        lines.append(f"| {r.model} | {r.approach} | {r.recall:.4f} | {r.precision:.4f} | "
                     f"{r.f1:.4f} | {r.pr_auc:.4f} | {r.roc_auc:.4f} |")
    return "\n".join(lines)


def update_readme(table, best):
    """Write the real scores between the markers in README.md."""
    if not config.README_PATH.is_file():
        return
    block = (f"<!-- RESULTS:START -->\n{to_markdown(table)}\n\n"
             f"Best model (chosen by validation PR-AUC): **{best['model_label']}** "
             f"with **{best['approach_label']}**.\n<!-- RESULTS:END -->")
    text = config.README_PATH.read_text(encoding="utf-8")
    text = re.sub(r"<!-- RESULTS:START -->.*?<!-- RESULTS:END -->", lambda _: block,
                  text, flags=re.DOTALL)
    config.README_PATH.write_text(text, encoding="utf-8")


def evaluate_saved_models():
    info_path = config.MODELS_DIR / "training_info.json"
    if not info_path.is_file():
        raise DataError("No trained models found. Run: python src/train_models.py")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    _, x_val, x_test, _, y_val, y_test = load_splits(info["quick_mode"])
    config.RESULTS_DIR.mkdir(exist_ok=True)
    config.FIGURES_DIR.mkdir(exist_ok=True)

    rows, reports = [], []
    for entry in info["models"]:
        key, approach = entry["model"], entry["approach"]
        label = config.MODEL_NAMES[key]
        approach_label = config.APPROACH_NAMES[approach]
        file_name = f"{key}__{approach}.joblib"
        print(f"Evaluating {label} | {approach_label} ...", flush=True)
        pipeline = joblib.load(config.MODELS_DIR / file_name)
        predicted = pipeline.predict(x_test)
        row = compute_metrics(y_test, predicted, fraud_scores(pipeline, x_test))
        row.update(model=label, approach=approach_label, file=file_name,
                   val_pr_auc=average_precision_score(y_val, fraud_scores(pipeline, x_val)))
        rows.append(row)
        report = classification_report(y_test, predicted, labels=[0, 1], digits=4,
                                       target_names=["Legitimate", "Fraud"], zero_division=0)
        reports.append(f"=== {label} | {approach_label} ===\n{report}\n")

    table = pd.DataFrame(rows)
    table = table[["model", "approach", "recall", "precision", "f1", "pr_auc", "roc_auc",
                   "accuracy", "val_pr_auc", "tn", "fp", "fn", "tp", "file"]]
    table = table.sort_values("pr_auc", ascending=False)
    table.to_csv(config.RESULTS_DIR / "model_comparison.csv", index=False)
    (config.RESULTS_DIR / "classification_reports.txt").write_text(
        "\n".join(reports), encoding="utf-8")

    # The best model is picked on VALIDATION data, so the test score stays unbiased.
    winner = table.loc[table["val_pr_auc"].idxmax()]
    best = {"file": winner["file"], "model_label": winner["model"],
            "approach_label": winner["approach"], "quick_mode": info["quick_mode"]}
    (config.MODELS_DIR / "best_model.json").write_text(
        json.dumps(best, indent=2), encoding="utf-8")

    # A few real test rows so the dashboard can demonstrate predictions.
    sample = x_test.assign(Class=y_test)
    sample = pd.concat([sample[sample.Class == 1].head(10), sample[sample.Class == 0].head(10)])
    sample.to_csv(config.RESULTS_DIR / "sample_transactions.csv", index=False)

    plot_confusion_matrices(table)
    plot_comparison(table)
    if info["quick_mode"]:
        print("\nQUICK MODE: scores use a small sample, so README.md was not updated.")
    else:
        update_readme(table, best)

    print("\n" + table[["model", "approach", "recall", "precision", "f1", "pr_auc"]]
          .to_string(index=False, float_format="{:.4f}".format))
    print(f"\nBest model: {best['model_label']} with {best['approach_label']}")
    return table


if __name__ == "__main__":
    try:
        evaluate_saved_models()
    except DataError as error:
        sys.exit(f"ERROR: {error}")
