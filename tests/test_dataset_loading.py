import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from kagglehub.exceptions import CredentialError

import config
from src.data_preprocessing import DataError, load_dataset


class DatasetLoadingTests(unittest.TestCase):
    def test_missing_default_dataset_downloads_from_kaggle_and_reuses_file(self):
        frame = pd.DataFrame({
            **{feature: [0.0] for feature in config.FEATURES},
            config.TARGET: [0],
        })

        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_path = Path(temporary_directory) / "data" / "creditcard.csv"
            dataset_path.parent.mkdir()

            def download_file(*args, **kwargs):
                dataset_path.touch()
                return str(dataset_path)

            with (
                patch.object(config, "DATA_PATH", dataset_path),
                patch("kagglehub.dataset_download", side_effect=download_file) as download,
                patch("src.data_preprocessing.pd.read_csv", return_value=frame),
            ):
                loaded = load_dataset(dataset_path)
                load_dataset(dataset_path)

            self.assertEqual(len(loaded), 1)
            download.assert_called_once_with(
                config.KAGGLE_DATASET_ID,
                path="creditcard.csv",
                output_dir=str(dataset_path.parent),
            )

    def test_missing_non_default_path_does_not_download(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            missing_path = Path(temporary_directory) / "custom.csv"
            with patch("kagglehub.dataset_download") as download:
                with self.assertRaises(DataError):
                    load_dataset(missing_path)
            download.assert_not_called()

    def test_kaggle_authentication_error_explains_required_secret(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_path = Path(temporary_directory) / "data" / "creditcard.csv"
            with (
                patch.object(config, "DATA_PATH", dataset_path),
                patch(
                    "kagglehub.dataset_download",
                    side_effect=CredentialError("Missing credentials"),
                ),
            ):
                with self.assertRaisesRegex(DataError, "KAGGLE_API_TOKEN"):
                    load_dataset(dataset_path)


if __name__ == "__main__":
    unittest.main()
