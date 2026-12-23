"""Load, validate, split and transform the transaction data."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler

import config


class DataError(Exception):
    """Raised when the dataset is missing or not in the expected format."""


def _download_dataset(path):
    """Download the original Kaggle CSV when the default local copy is missing."""
    from kagglehub import dataset_download
    from kagglehub.exceptions import (
        BackendError,
        CredentialError,
        DataCorruptionError,
        KaggleApiHTTPError,
        KaggleEnvironmentError,
        NotFoundError,
        UnauthenticatedError,
    )

    try:
        downloaded_path = Path(dataset_download(
            config.KAGGLE_DATASET_ID,
            path=path.name,
            output_dir=str(path.parent),
        ))
    except (CredentialError, UnauthenticatedError) as error:
        raise DataError(
            "Kaggle authentication is required to download the dataset. "
            "Set the KAGGLE_API_TOKEN environment variable using a token from "
            "https://www.kaggle.com/settings/api."
        ) from error
    except (
        BackendError,
        DataCorruptionError,
        KaggleApiHTTPError,
        KaggleEnvironmentError,
        NotFoundError,
    ) as error:
        raise DataError(
            f"Could not download the Kaggle dataset. Check Kaggle access and "
            f"the KAGGLE_API_TOKEN setting: {error}"
        ) from error

    if not downloaded_path.is_file():
        raise DataError(f"Kaggle did not provide the expected file: {downloaded_path}")
    return downloaded_path


def validate_transactions(frame, require_target=True):
    """Check columns, types and values. Returns the frame if it is valid."""
    required = config.FEATURES + ([config.TARGET] if require_target else [])
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise DataError(f"Missing columns: {', '.join(missing)}")
    if frame.empty:
        raise DataError("The file has no rows.")
    non_numeric = [c for c in required if not pd.api.types.is_numeric_dtype(frame[c])]
    if non_numeric:
        raise DataError(f"These columns must be numeric: {', '.join(non_numeric)}")
    if require_target:
        if frame[config.TARGET].isna().any():
            raise DataError("The Class column cannot contain missing values.")
        if not set(frame[config.TARGET].unique()) <= {0, 1}:
            raise DataError("The Class column may contain only 0 and 1.")
    non_finite = [
        column for column in required
        if np.isinf(frame[column].dropna().to_numpy()).any()
    ]
    if non_finite:
        raise DataError(f"These columns must contain finite values: {', '.join(non_finite)}")
    return frame


def load_dataset(path=config.DATA_PATH):
    """Read creditcard.csv and validate it."""
    path = Path(path)
    if not path.is_file():
        if path == config.DATA_PATH:
            path = _download_dataset(path)
        else:
            raise DataError(
                f"Dataset not found: {path}\n"
                f"Download it from {config.DATASET_URL} or provide a valid path."
            )
    try:
        frame = pd.read_csv(path)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
        raise DataError(f"Could not read {path.name}: {error}") from error
    return validate_transactions(frame)


def missing_value_report(frame):
    """Number of missing values in every column."""
    return frame.isna().sum().rename("missing_values").to_frame()


def clean_dataset(frame):
    """Remove incomplete and duplicate rows.

    Duplicates are removed BEFORE splitting, so that the same transaction
    cannot appear in both the training data and the test data.
    """
    return frame.dropna().drop_duplicates().reset_index(drop=True)


def split_dataset(frame):
    """Stratified train / validation / test split."""
    features, target = frame[config.FEATURES], frame[config.TARGET].astype(int)
    holdout = config.VALIDATION_SIZE + config.TEST_SIZE
    x_train, x_rest, y_train, y_rest = train_test_split(
        features, target, test_size=holdout, stratify=target,
        random_state=config.RANDOM_STATE)
    x_val, x_test, y_val, y_test = train_test_split(
        x_rest, y_rest, test_size=config.TEST_SIZE / holdout, stratify=y_rest,
        random_state=config.RANDOM_STATE)
    return x_train, x_val, x_test, y_train, y_val, y_test


def load_splits(quick=False):
    """Load, clean and split. quick=True uses a smaller stratified sample."""
    frame = clean_dataset(load_dataset())
    if quick:
        frame, _ = train_test_split(
            frame, train_size=config.QUICK_FRACTION, stratify=frame[config.TARGET],
            random_state=config.RANDOM_STATE)
    return split_dataset(frame)


def build_preprocessor():
    """Scale Time and Amount; keep the PCA columns as they are.

    Amount is very skewed, so it is log-transformed before scaling.
    The scaler is fitted on training data only, because it is part of the model pipeline.
    """
    amount_steps = Pipeline([
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", RobustScaler()),
    ])
    return ColumnTransformer(
        [("amount", amount_steps, ["Amount"]), ("time", RobustScaler(), ["Time"])],
        remainder="passthrough")
