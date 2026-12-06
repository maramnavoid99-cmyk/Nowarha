
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.data_loader import read_csv_file, load_data


class TestDataLoader(unittest.TestCase):

    def test_missing_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            missing_file = Path(temp_dir) / "missing.csv"

            with self.assertRaises(FileNotFoundError):
                read_csv_file(missing_file)

    def test_empty_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            empty_file = Path(temp_dir) / "empty.csv"
            empty_file.write_text("", encoding="utf-8")

            with self.assertRaises(ValueError):
                read_csv_file(empty_file)

    def test_missing_required_columns(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)

            main_data = pd.DataFrame({
                "house_id": [1],
                "device": ["TV"],
                "watt": [200]
            })

            summary_data = pd.DataFrame({
                "device": ["TV"]
            })

            main_data.to_csv(
                temp_path / "egypt_household_data.csv",
                index=False
            )

            summary_data.to_csv(
                temp_path / "devices_summary.csv",
                index=False
            )

            with patch("src.data_loader.DATA_DIR", temp_path):
                with self.assertRaises(ValueError):
                    load_data()


if __name__ == "__main__":
    unittest.main(verbosity=2)
