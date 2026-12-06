
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.historical_data import (
    APPROVED_DEVICES,
    END_DATE,
    START_DATE,
    generate_monthly_records,
    load_and_validate_source_data,
    validate_historical_data,
)


class TestHistoricalData(unittest.TestCase):

    def setUp(self):
        # Create two complete households.
        records = []

        for house_id in [1, 2]:
            for device, watt in APPROVED_DEVICES.items():
                records.append({
                    "house_id": house_id,
                    "device": device,
                    "watt": watt,
                    "hours_day": 2.0
                })

        self.source_df = pd.DataFrame(records)

        self.months = pd.date_range(
            start=START_DATE,
            end=END_DATE,
            freq="MS"
        )

        self.temp_dir = tempfile.TemporaryDirectory()
        self.input_file = (
            Path(self.temp_dir.name) / "source.csv"
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def save_source_data(self, df):
        df.to_csv(
            self.input_file,
            index=False,
            encoding="utf-8-sig"
        )

    def test_valid_source_data_is_loaded(self):
        self.save_source_data(self.source_df)

        result = load_and_validate_source_data(
            self.input_file
        )

        self.assertEqual(len(result), 20)
        self.assertEqual(result["house_id"].nunique(), 2)
        self.assertEqual(result["device"].nunique(), 10)

    def test_missing_required_column_is_rejected(self):
        invalid_df = self.source_df.drop(
            columns=["watt"]
        )

        self.save_source_data(invalid_df)

        with self.assertRaises(ValueError):
            load_and_validate_source_data(
                self.input_file
            )

    def test_incorrect_device_power_is_rejected(self):
        invalid_df = self.source_df.copy()
        invalid_df.loc[0, "watt"] = 999

        self.save_source_data(invalid_df)

        with self.assertRaises(ValueError):
            load_and_validate_source_data(
                self.input_file
            )

    def test_duplicate_household_device_records_are_rejected(self):
        invalid_df = pd.concat(
            [
                self.source_df,
                self.source_df.iloc[[0]]
            ],
            ignore_index=True
        )

        self.save_source_data(invalid_df)

        with self.assertRaises(ValueError):
            load_and_validate_source_data(
                self.input_file
            )

    def test_incomplete_household_is_rejected(self):
        invalid_df = self.source_df[
            ~(
                (self.source_df["house_id"] == 1)
                & (self.source_df["device"] == "تكييف")
            )
        ].copy()

        self.save_source_data(invalid_df)

        with self.assertRaises(ValueError):
            load_and_validate_source_data(
                self.input_file
            )

    def test_invalid_daily_hours_are_rejected(self):
        invalid_df = self.source_df.copy()
        invalid_df.loc[0, "hours_day"] = 25

        self.save_source_data(invalid_df)

        with self.assertRaises(ValueError):
            load_and_validate_source_data(
                self.input_file
            )

    def test_historical_generation_creates_expected_records(self):
        historical_df = generate_monthly_records(
            self.source_df,
            self.months
        )

        expected_records = (
            len(self.source_df) * len(self.months)
        )

        self.assertEqual(
            len(historical_df),
            expected_records
        )

        self.assertEqual(len(historical_df), 240)

        self.assertEqual(
            historical_df["date"].nunique(),
            12
        )

    def test_generated_data_passes_validation(self):
        historical_df = generate_monthly_records(
            self.source_df,
            self.months
        )

        result = validate_historical_data(
            historical_df,
            self.source_df,
            self.months
        )

        self.assertTrue(result)

    def test_generation_is_reproducible(self):
        first_result = generate_monthly_records(
            self.source_df,
            self.months
        )

        second_result = generate_monthly_records(
            self.source_df,
            self.months
        )

        pd.testing.assert_frame_equal(
            first_result,
            second_result
        )

    def test_missing_month_is_detected(self):
        historical_df = generate_monthly_records(
            self.source_df,
            self.months
        )

        missing_month = self.months[0]

        invalid_df = historical_df[
            historical_df["date"] != missing_month
        ].copy()

        with self.assertRaises(ValueError):
            validate_historical_data(
                invalid_df,
                self.source_df,
                self.months
            )

    def test_duplicate_generated_record_is_detected(self):
        historical_df = generate_monthly_records(
            self.source_df,
            self.months
        )

        invalid_df = pd.concat(
            [
                historical_df,
                historical_df.iloc[[0]]
            ],
            ignore_index=True
        )

        with self.assertRaises(ValueError):
            validate_historical_data(
                invalid_df,
                self.source_df,
                self.months
            )


if __name__ == "__main__":
    unittest.main()
