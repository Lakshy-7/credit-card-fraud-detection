# Credit Card Fraud Detection Using Machine Learning

**Live Demo:** https://credit-card-fraud-detection-b5qq.onrender.com  
**Developer:** Lakshy Choudhary · [GitHub](https://github.com/Lakshy-7) · [Portfolio](https://portfolio-app-iaoh.vercel.app/)
**Domain:** Machine Learning / Cyber Security / Financial Fraud Detection

## Overview
A Python project that detects fraudulent card transactions. It compares five models under
three training approaches and shows the results in a Streamlit dashboard.

## Problem Statement
Fraud is a tiny share of all transactions (about 0.17% in this dataset). A model that marks
everything as legitimate is over 99% accurate but catches no fraud.

## Objectives
- Explore an imbalanced transaction dataset.
- Compare models and resampling methods without data leakage.
- Judge models by fraud Recall, Precision, F1 and PR-AUC.
- Give a simple interface for checking new transactions.

## Technologies
Python, pandas, NumPy, scikit-learn, imbalanced-learn, Matplotlib, Seaborn, Plotly, Streamlit, Jupyter.

## Algorithms
| Model | Notes |
|---|---|
| Logistic Regression | Linear baseline |
| Random Forest | 100 trees, depth 12 |
| K-Nearest Neighbors | 5 neighbours |
| Support Vector Machine | RBF kernel approximated with Nystroem, then linear SVM (for speed) |
| Artificial Neural Network | scikit-learn MLP, layers 64 and 32 |

Each is trained on: the original imbalanced data, Random Under-Sampling, and SMOTE.

## Dataset
[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) by the
Machine Learning Group, ULB. European card transactions over two days in September 2013:
284,807 rows, 492 frauds. `V1`-`V28` are anonymised PCA features.

## Method
1. Validate the data, then remove duplicate rows.
2. Split 60% train, 20% validation, 20% test (stratified).
3. Fit scaling and resampling on **training data only**.
4. Pick the best model using validation PR-AUC.
5. Report scores on the test set.

## Architecture
```
data/creditcard.csv -> data_preprocessing -> train_models -> models/
                              |                   |
                    exploratory_analysis    evaluate_models -> results/, visualizations/
                                                  |
                                       predict.py and app.py
```

## Installation (Windows, Python 3.10 - 3.13)
```
python -m venv venv
venv\\Scripts\\activate
pip install -r requirements.txt
```
If PowerShell blocks activation, use the VS Code **Command Prompt** terminal instead.

## How to Run
Put `creditcard.csv` in `data/`, then:
```
python src/exploratory_analysis.py
python src/train_models.py --quick      (fast trial)
python src/train_models.py              (full training, can take a long time)
streamlit run app.py
```
Predict from a file: `python src/predict.py --input results/sample_transactions.csv`

### Render deployment
Add `KAGGLE_API_TOKEN` as a secret environment variable in Render. Generate the token
from [Kaggle API settings](https://www.kaggle.com/settings/api) on an account with access
to the [dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). If
`data/creditcard.csv` is absent, the app downloads the original CSV from Kaggle at runtime;
the CSV is not stored in GitHub.

## Results
The table below is filled automatically by a full training run.

<!-- RESULTS:START -->
| Model | Approach | Recall | Precision | F1 | PR-AUC | ROC-AUC |
|---|---|---|---|---|---|---|
| Artificial Neural Network | Original (imbalanced) | 0.7789 | 0.9024 | 0.8362 | 0.8477 | 0.9687 |
| Random Forest | Original (imbalanced) | 0.7684 | 0.9733 | 0.8588 | 0.8473 | 0.9741 |
| Artificial Neural Network | SMOTE | 0.8316 | 0.7596 | 0.7940 | 0.8373 | 0.9549 |
| Random Forest | SMOTE | 0.8000 | 0.6609 | 0.7238 | 0.8210 | 0.9858 |
| K-Nearest Neighbors | Original (imbalanced) | 0.7579 | 0.9730 | 0.8521 | 0.8072 | 0.9209 |
| Logistic Regression | Original (imbalanced) | 0.6211 | 0.8676 | 0.7239 | 0.7473 | 0.9693 |
| Random Forest | Random Under-Sampling | 0.9053 | 0.0680 | 0.1265 | 0.7357 | 0.9790 |
| Logistic Regression | SMOTE | 0.8947 | 0.0556 | 0.1047 | 0.7315 | 0.9631 |
| Logistic Regression | Random Under-Sampling | 0.9158 | 0.0507 | 0.0961 | 0.6976 | 0.9635 |
| Artificial Neural Network | Random Under-Sampling | 0.8737 | 0.0433 | 0.0826 | 0.6755 | 0.9681 |
| K-Nearest Neighbors | SMOTE | 0.8421 | 0.5442 | 0.6612 | 0.6369 | 0.9312 |
| Support Vector Machine | SMOTE | 0.8842 | 0.1165 | 0.2059 | 0.6057 | 0.9755 |
| K-Nearest Neighbors | Random Under-Sampling | 0.9158 | 0.0687 | 0.1278 | 0.5453 | 0.9651 |
| Support Vector Machine | Random Under-Sampling | 0.9263 | 0.0359 | 0.0691 | 0.5259 | 0.9747 |
| Support Vector Machine | Original (imbalanced) | 0.0000 | 0.0000 | 0.0000 | 0.3031 | 0.9449 |

Best model (chosen by validation PR-AUC): **Random Forest** with **SMOTE**.
<!-- RESULTS:END -->

## Screenshots
Add dashboard screenshots to `visualizations/` and link them here, for example:
`![Dashboard](visualizations/dashboard.png)`

## Limitations
- Data covers only two days of 2013, and features are anonymised.
- A random split does not test how the model handles future fraud patterns.
- Models use mostly default settings; there is no hyperparameter search.
- The risk score is not a calibrated probability.
- For learning only; not for real financial decisions.

## Future Improvements
Time-based validation, hyperparameter tuning, decision threshold tuning, probability
calibration, XGBoost or LightGBM, and SHAP explanations.

## Acknowledgements
Dataset: Machine Learning Group, ULB. Libraries: the authors of the packages listed above.
SMOTE was introduced by Chawla et al. (2002).

## License
Code: MIT (see `LICENSE`). The dataset has its own license.

## Upload to GitHub
Create an empty repository named `credit-card-fraud-detection` on GitHub first.
```
git init
git add .
git commit -m "Initial commit: Credit Card Fraud Detection ML Project"
git branch -M main
git remote add origin https://github.com/Lakshy-7/credit-card-fraud-detection.git
git push -u origin main
```
