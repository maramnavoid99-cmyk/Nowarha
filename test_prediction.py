
import unittest

import numpy as np
import pandas as pd

from src.prediction import train_prediction_model


class TestPredictionModel(unittest.TestCase):

    def setUp(self):
        # Create a controlled dataset with 10 households
        # and 2 devices per household.
        records = []

        for house_id in range(1, 11):
            records.append({
                "house_id": house_id,
                "device": "تكييف",
                "watt": 1250,
                "hours_day": 2.0 + house_id * 0.1,
                "kwh_month": 1250 * (2.0 + house_id * 0.1) * 30 / 1000
            })

            records.append({
                "house_id": house_id,
                "device": "ثلاجة",
                "watt": 550,
                "hours_day": 2.0,
                "kwh_month": 550 * 2.0 * 30 / 1000
            })

        self.df = pd.DataFrame(records)

    def test_model_trains_successfully(self):
        results = train_prediction_model(self.df)

        self.assertIsInstance(results, dict)
        self.assertIn("model", results)
        self.assertIn("preprocessor", results)
        self.assertIn("predictions", results)

    def test_required_metrics_are_returned(self):
        results = train_prediction_model(self.df)

        required_metrics = [
            "mae",
            "mse",
            "rmse",
            "r2"
        ]

        for metric in required_metrics:
            self.assertIn(metric, results)
            self.assertTrue(np.isfinite(results[metric]))

    def test_predictions_match_test_records_count(self):
        results = train_prediction_model(self.df)

        self.assertEqual(
            len(results["predictions"]),
            len(results["y_test"])
        )

    def test_household_split_counts_are_correct(self):
        results = train_prediction_model(self.df)

        self.assertEqual(results["train_households"], 8)
        self.assertEqual(results["test_households"], 2)

    def test_record_counts_are_correct(self):
        results = train_prediction_model(self.df)

        self.assertEqual(results["original_records"], 20)
        self.assertEqual(results["valid_records"], 20)
        self.assertEqual(results["excluded_records"], 0)

    def test_missing_required_column_is_rejected(self):
        invalid_df = self.df.drop(columns=["watt"])

        with self.assertRaises(ValueError):
            train_prediction_model(invalid_df)

    def test_empty_dataframe_is_rejected(self):
        empty_df = pd.DataFrame(
            columns=[
                "house_id",
                "device",
                "watt",
                "hours_day",
                "kwh_month"
            ]
        )

        with self.assertRaises(ValueError):
            train_prediction_model(empty_df)

    def test_invalid_records_are_excluded(self):
        invalid_df = self.df.copy()

        invalid_row = invalid_df.iloc[[0]].copy()
        invalid_row["hours_day"] = 30

        invalid_df = pd.concat(
            [invalid_df, invalid_row],
            ignore_index=True
        )

        results = train_prediction_model(invalid_df)

        self.assertEqual(results["original_records"], 21)
        self.assertEqual(results["valid_records"], 20)
        self.assertEqual(results["excluded_records"], 1)

    def test_duplicate_household_device_records_are_rejected(self):
        duplicate_df = pd.concat(
            [self.df, self.df.iloc[[0]]],
            ignore_index=True
        )

        with self.assertRaises(ValueError):
            train_prediction_model(duplicate_df)

    def test_negative_consumption_records_are_excluded(self):
        invalid_df = self.df.copy()
        invalid_df.loc[0, "kwh_month"] = -10

        results = train_prediction_model(invalid_df)

        self.assertEqual(results["excluded_records"], 1)
        self.assertEqual(results["valid_records"], 19)

    def test_one_household_is_not_enough(self):
        one_house_df = self.df[
            self.df["house_id"] == 1
        ].copy()

        with self.assertRaises(ValueError):
            train_prediction_model(one_house_df)


if __name__ == "__main__":
    unittest.main()

