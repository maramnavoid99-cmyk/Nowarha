
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.forecasting import (
    REQUIRED_COLUMNS,
    FEATURE_COLUMNS,
    APPROVED_DEVICES,
    validate_historical_data,
    create_features,
    build_model,
    calculate_metrics,
    evaluate_one_step,
    evaluate_recursive,
    prepare_future_data,
    validate_future_forecast,
    save_forecast_reports,
)


# =========================================================
# 1. TEST HELPERS
# =========================================================

def create_sample_data(
    start="2026-01-01",
    periods=6,
    houses=(1, 2)
):
    """
    Create a small, valid synthetic historical dataset.
    Includes all approved devices and complete monthly coverage.
    """

    dates = pd.date_range(
        start=start,
        periods=periods,
        freq="MS"
    )

    records = []

    for house_id in houses:

        for device_index, (device, watt) in enumerate(
            APPROVED_DEVICES.items()
        ):

            for date in dates:

                hours = (
                    1.0
                    + date.month * 0.1
                    + house_id * 0.01
                    + device_index * 0.001
                )

                kwh = (
                    watt
                    * hours
                    * date.days_in_month
                    / 1000
                )

                records.append({
                    "date": date,
                    "year": date.year,
                    "month": date.month,
                    "house_id": house_id,
                    "device": device,
                    "watt": watt,
                    "hours_day": round(hours, 3),
                    "kwh_month": round(kwh, 3),
                    "data_source": "synthetic"
                })

    return pd.DataFrame(
        records,
        columns=REQUIRED_COLUMNS
    )


class DummyModel:
    """
    Lightweight model used to test recursive evaluation
    without training a real Random Forest model.
    """

    def __init__(self, multiplier=1.1):
        self.multiplier = multiplier
        self.calls = []

    def predict(self, features):

        self.calls.append(
            features.copy()
        )

        return (
            features["lag_1"].to_numpy()
            * self.multiplier
        )


# =========================================================
# 2. HISTORICAL DATA VALIDATION TESTS
# =========================================================

class TestHistoricalDataValidation(unittest.TestCase):

    def setUp(self):
        self.df = create_sample_data()

    def test_valid_historical_data_passes(self):

        result = validate_historical_data(
            self.df
        )

        self.assertIsInstance(
            result,
            pd.DataFrame
        )

        self.assertEqual(
            len(result),
            len(self.df)
        )

        self.assertFalse(
            result.duplicated(
                ["date", "house_id", "device"]
            ).any()
        )

    def test_non_dataframe_is_rejected(self):

        with self.assertRaises(TypeError):
            validate_historical_data(
                ["invalid"]
            )

    def test_empty_dataframe_is_rejected(self):

        with self.assertRaises(ValueError):
            validate_historical_data(
                pd.DataFrame()
            )

    def test_missing_required_column_is_rejected(self):

        df = self.df.drop(
            columns=["watt"]
        )

        with self.assertRaises(ValueError):
            validate_historical_data(df)

    def test_duplicate_column_names_are_rejected(self):

        df = self.df.copy()

        df.columns = [
            "date",
            "year",
            "month",
            "house_id",
            "device",
            "watt",
            "hours_day",
            "kwh_month",
            "data_source"
        ]

        df.insert(
            1,
            "duplicate",
            df["year"]
        )

        df.columns = [
            "date",
            "year",
            "year",
            "month",
            "house_id",
            "device",
            "watt",
            "hours_day",
            "kwh_month",
            "data_source"
        ]

        with self.assertRaises(ValueError):
            validate_historical_data(df)

    def test_duplicate_records_are_rejected(self):

        df = pd.concat(
            [self.df, self.df.iloc[[0]]],
            ignore_index=True
        )

        with self.assertRaises(ValueError):
            validate_historical_data(df)

    def test_incorrect_device_wattage_is_rejected(self):

        df = self.df.copy()

        df.loc[df.index[0], "watt"] += 100

        with self.assertRaises(ValueError):
            validate_historical_data(df)

    def test_unknown_device_is_rejected(self):

        df = self.df.copy()

        df.loc[df.index[0], "device"] = "Unknown Device"

        with self.assertRaises(ValueError):
            validate_historical_data(df)

    def test_invalid_daily_hours_are_rejected(self):

        df = self.df.copy()

        df.loc[df.index[0], "hours_day"] = 25

        with self.assertRaises(ValueError):
            validate_historical_data(df)

    def test_negative_consumption_is_rejected(self):

        df = self.df.copy()

        df.loc[df.index[0], "kwh_month"] = -1

        with self.assertRaises(ValueError):
            validate_historical_data(df)

    def test_non_synthetic_source_is_rejected(self):

        df = self.df.copy()

        df.loc[df.index[0], "data_source"] = "real"

        with self.assertRaises(ValueError):
            validate_historical_data(df)

    def test_missing_month_is_rejected(self):

        # Create an independent copy before filtering.
        df = self.df.copy()

        df = df[
            df["date"] != pd.Timestamp("2026-03-01")
        ].copy()

        with self.assertRaises(ValueError):
            validate_historical_data(df)

    def test_inconsistent_consumption_formula_is_rejected(self):

        df = self.df.copy()

        df.loc[df.index[0], "kwh_month"] += 1

        with self.assertRaises(ValueError):
            validate_historical_data(df)

    def test_incomplete_household_device_coverage_is_rejected(self):

        df = self.df.copy()

        df = df.drop(
            df[
                (df["house_id"] == 1)
                &
                (df["device"] == "تكييف")
                &
                (df["date"] == pd.Timestamp("2026-03-01"))
            ].index
        )

        with self.assertRaises(ValueError):
            validate_historical_data(df)


# =========================================================
# 3. FEATURE CREATION TESTS
# =========================================================

class TestFeatureCreation(unittest.TestCase):

    def setUp(self):

        self.df = create_sample_data(
            periods=6,
            houses=(1,)
        )

    def test_required_features_are_created(self):

        result = create_features(
            self.df
        )

        for column in FEATURE_COLUMNS:
            self.assertIn(
                column,
                result.columns
            )

    def test_lag_and_rolling_features_are_correct(self):

        result = create_features(
            self.df
        )

        first_device = (
            result[
                result["device"] == "تكييف"
            ]
            .sort_values("date")
            .reset_index(drop=True)
        )

        original_device = (
            self.df[
                self.df["device"] == "تكييف"
            ]
            .sort_values("date")
            .reset_index(drop=True)
        )

        self.assertEqual(
            len(first_device),
            3
        )

        self.assertAlmostEqual(
            first_device.loc[0, "lag_1"],
            original_device.loc[2, "kwh_month"]
        )

        self.assertAlmostEqual(
            first_device.loc[0, "lag_2"],
            original_device.loc[1, "kwh_month"]
        )

        expected_rolling_mean = (
            original_device.loc[:2, "kwh_month"].mean()
        )

        self.assertAlmostEqual(
            first_device.loc[0, "rolling_mean_3"],
            expected_rolling_mean
        )

    def test_feature_creation_does_not_modify_original_data(self):

        original = self.df.copy(deep=True)

        create_features(
            self.df
        )

        pd.testing.assert_frame_equal(
            self.df,
            original
        )

    def test_missing_feature_column_is_rejected(self):

        df = self.df.drop(
            columns=["kwh_month"]
        )

        with self.assertRaises(ValueError):
            create_features(df)

    def test_invalid_date_is_rejected(self):

        df = self.df.copy()

        df["date"] = df["date"].astype(object)

        df.loc[df.index[0], "date"] = "invalid-date"

        with self.assertRaises(ValueError):
            create_features(df)


# =========================================================
# 4. MODEL BUILDING TESTS
# =========================================================

class TestModelBuilding(unittest.TestCase):

    def test_model_is_created(self):

        model = build_model()

        self.assertIsNotNone(model)

        self.assertTrue(
            hasattr(model, "fit")
        )

        self.assertTrue(
            hasattr(model, "predict")
        )

    def test_model_can_fit_and_predict(self):

        df = create_features(
            create_sample_data(
                periods=6,
                houses=(1, 2)
            )
        )

        X = df[FEATURE_COLUMNS]

        y = df["kwh_month"]

        model = build_model()

        model.fit(X, y)

        predictions = model.predict(X)

        self.assertEqual(
            len(predictions),
            len(y)
        )

        self.assertTrue(
            np.isfinite(predictions).all()
        )


# =========================================================
# 5. METRICS TESTS
# =========================================================

class TestForecastMetrics(unittest.TestCase):

    def test_metrics_are_calculated_correctly(self):

        result = calculate_metrics(
            y_true=[10, 20, 30],
            predictions=[10, 18, 32],
            model_name="Test Model"
        )

        self.assertEqual(
            result["model"],
            "Test Model"
        )

        self.assertAlmostEqual(
            result["MAE"],
            4 / 3
        )

        self.assertAlmostEqual(
            result["MSE"],
            8 / 3
        )

        self.assertAlmostEqual(
            result["RMSE"],
            np.sqrt(8 / 3)
        )

        self.assertTrue(
            np.isfinite(result["R2"])
        )

    def test_different_array_lengths_are_rejected(self):

        with self.assertRaises(ValueError):
            calculate_metrics(
                [10, 20],
                [10],
                "Test Model"
            )

    def test_empty_arrays_are_rejected(self):

        with self.assertRaises(ValueError):
            calculate_metrics(
                [],
                [],
                "Test Model"
            )

    def test_invalid_actual_values_are_rejected(self):

        with self.assertRaises(ValueError):
            calculate_metrics(
                [10, np.nan],
                [10, 20],
                "Test Model"
            )

    def test_invalid_predictions_are_rejected(self):

        with self.assertRaises(ValueError):
            calculate_metrics(
                [10, 20],
                [10, np.inf],
                "Test Model"
            )


# =========================================================
# 6. ONE-STEP EVALUATION TESTS
# =========================================================

class TestOneStepEvaluation(unittest.TestCase):

    def test_one_step_evaluation_saves_reports(self):

        model = DummyModel()

        X_test = pd.DataFrame({
            "lag_1": [10.0, 20.0, 30.0],
            "device": ["تكييف", "ثلاجة", "تلفزيون"],
            "watt": [1250, 550, 200],
            "lag_2": [9.0, 19.0, 29.0],
            "rolling_mean_3": [8.0, 18.0, 28.0],
            "month_sin": [0.5, 0.5, 0.5],
            "month_cos": [0.8, 0.8, 0.8]
        })

        y_test = pd.Series(
            [12.0, 22.0, 32.0]
        )

        test_df = pd.DataFrame({
            "date": pd.to_datetime([
                "2026-09-01",
                "2026-09-01",
                "2026-09-01"
            ]),
            "house_id": [1, 1, 1],
            "device": ["تكييف", "ثلاجة", "تلفزيون"],
            "kwh_month": y_test
        })

        with tempfile.TemporaryDirectory() as temp_dir:

            reports_dir = Path(temp_dir)

            best_model, comparison, results = (
                evaluate_one_step(
                    model,
                    X_test,
                    y_test,
                    test_df,
                    reports_dir
                )
            )

            self.assertIn(
                best_model,
                [
                    "Random Forest",
                    "Last-Month Naive Forecast"
                ]
            )

            self.assertEqual(
                len(comparison),
                2
            )

            self.assertEqual(
                len(results),
                3
            )

            self.assertTrue(
                (reports_dir / "forecast_model_comparison.csv").exists()
            )

            self.assertTrue(
                (reports_dir / "forecast_test_results.csv").exists()
            )

            self.assertTrue(
                (reports_dir / "forecast_device_errors.csv").exists()
            )


# =========================================================
# 7. RECURSIVE EVALUATION TESTS
# =========================================================

class TestRecursiveEvaluation(unittest.TestCase):

    def setUp(self):

        self.df = create_sample_data(
            periods=6,
            houses=(1, 2)
        )

    def test_recursive_evaluation_saves_reports(self):

        model = DummyModel()

        with tempfile.TemporaryDirectory() as temp_dir:

            comparison, results = evaluate_recursive(
                model,
                self.df,
                "2026-05-01",
                "2026-06-01",
                temp_dir
            )

            self.assertEqual(
                len(model.calls),
                2
            )

            self.assertEqual(
                len(comparison),
                2
            )

            self.assertEqual(
                len(results),
                2 * 2 * len(APPROVED_DEVICES)
            )

            self.assertTrue(
                (
                    Path(temp_dir)
                    / "forecast_recursive_test_results.csv"
                ).exists()
            )

            self.assertTrue(
                (
                    Path(temp_dir)
                    / "forecast_recursive_model_comparison.csv"
                ).exists()
            )

    def test_recursive_predictions_use_previous_model_predictions(self):

        model = DummyModel(
            multiplier=1.1
        )

        with tempfile.TemporaryDirectory() as temp_dir:

            evaluate_recursive(
                model,
                self.df,
                "2026-05-01",
                "2026-06-01",
                temp_dir
            )

        first_month_predictions = (
            model.calls[0]["lag_1"].to_numpy()
            * 1.1
        )

        second_month_lag_1 = (
            model.calls[1]["lag_1"].to_numpy()
        )

        np.testing.assert_allclose(
            second_month_lag_1,
            first_month_predictions
        )

    def test_recursive_evaluation_rejects_invalid_date_range(self):

        with tempfile.TemporaryDirectory() as temp_dir:

            with self.assertRaises(ValueError):

                evaluate_recursive(
                    DummyModel(),
                    self.df,
                    "2026-06-01",
                    "2026-05-01",
                    temp_dir
                )

    def test_recursive_evaluation_rejects_missing_columns(self):

        df = self.df.drop(
            columns=["kwh_month"]
        )

        with tempfile.TemporaryDirectory() as temp_dir:

            with self.assertRaises(ValueError):

                evaluate_recursive(
                    DummyModel(),
                    df,
                    "2026-05-01",
                    "2026-06-01",
                    temp_dir
                )

    def test_recursive_evaluation_rejects_insufficient_history(self):

        with tempfile.TemporaryDirectory() as temp_dir:

            with self.assertRaises(ValueError):

                evaluate_recursive(
                    DummyModel(),
                    self.df,
                    "2026-01-01",
                    "2026-02-01",
                    temp_dir
                )

    def test_recursive_evaluation_rejects_missing_test_month(self):

        df = self.df[
            self.df["date"] != pd.Timestamp("2026-05-01")
        ].copy()

        with tempfile.TemporaryDirectory() as temp_dir:

            with self.assertRaises(ValueError):

                evaluate_recursive(
                    DummyModel(),
                    df,
                    "2026-05-01",
                    "2026-06-01",
                    temp_dir
                )


# =========================================================
# 8. FUTURE DATA PREPARATION TESTS
# =========================================================

class TestFutureDataPreparation(unittest.TestCase):

    def setUp(self):

        self.df = create_sample_data(
            periods=6,
            houses=(1, 2)
        )

    def test_future_data_is_generated(self):

        future_df = prepare_future_data(
            self.df
        )

        self.assertFalse(
            future_df.empty
        )

        self.assertEqual(
            len(future_df),
            2 * len(APPROVED_DEVICES)
        )

    def test_future_date_is_next_month(self):

        future_df = prepare_future_data(
            self.df
        )

        self.assertEqual(
            future_df["date"].nunique(),
            1
        )

        self.assertEqual(
            future_df["date"].iloc[0],
            pd.Timestamp("2026-07-01")
        )

    def test_future_features_are_complete(self):

        future_df = prepare_future_data(
            self.df
        )

        for column in FEATURE_COLUMNS:
            self.assertIn(
                column,
                future_df.columns
            )

        self.assertTrue(
            np.isfinite(
                future_df[
                    FEATURE_COLUMNS[1:]
                ].to_numpy(dtype=float)
            ).all()
        )

    def test_missing_latest_month_for_a_pair_is_rejected(self):

        df = self.df[
            ~(
                (self.df["house_id"] == 1)
                &
                (self.df["device"] == "تكييف")
                &
                (self.df["date"] == pd.Timestamp("2026-06-01"))
            )
        ].copy()

        with self.assertRaises(ValueError):
            prepare_future_data(df)


# =========================================================
# 9. FUTURE FORECAST VALIDATION TESTS
# =========================================================

class TestFutureForecastValidation(unittest.TestCase):

    def setUp(self):

        self.historical_df = create_sample_data(
            periods=6,
            houses=(1, 2)
        )

        self.future_df = prepare_future_data(
            self.historical_df
        )

        self.future_df["forecast_kwh_month"] = (
            self.future_df["lag_1"]
        )

    def test_valid_future_forecast_passes(self):

        result = validate_future_forecast(
            self.future_df,
            self.historical_df
        )

        self.assertTrue(result)

    def test_negative_forecast_is_rejected(self):

        df = self.future_df.copy()

        df.loc[
            df.index[0],
            "forecast_kwh_month"
        ] = -1

        with self.assertRaises(ValueError):

            validate_future_forecast(
                df,
                self.historical_df
            )

    def test_infinite_forecast_is_rejected(self):

        df = self.future_df.copy()

        df.loc[
            df.index[0],
            "forecast_kwh_month"
        ] = np.inf

        with self.assertRaises(ValueError):

            validate_future_forecast(
                df,
                self.historical_df
            )

    def test_missing_household_device_pair_is_rejected(self):

        df = self.future_df.iloc[:-1].copy()

        with self.assertRaises(ValueError):

            validate_future_forecast(
                df,
                self.historical_df
            )

    def test_duplicate_future_pair_is_rejected(self):

        df = pd.concat(
            [
                self.future_df,
                self.future_df.iloc[[0]]
            ],
            ignore_index=True
        )

        with self.assertRaises(ValueError):

            validate_future_forecast(
                df,
                self.historical_df
            )

    def test_multiple_forecast_months_are_rejected(self):

        df = self.future_df.copy()

        df.loc[
            df.index[0],
            "date"
        ] = pd.Timestamp("2026-08-01")

        with self.assertRaises(ValueError):

            validate_future_forecast(
                df,
                self.historical_df
            )


# =========================================================
# 10. FORECAST REPORT SAVING TESTS
# =========================================================

class TestForecastReportSaving(unittest.TestCase):

    def setUp(self):

        self.historical_df = create_sample_data(
            periods=6,
            houses=(1, 2)
        )

        self.future_df = prepare_future_data(
            self.historical_df
        )

        self.future_df["forecast_kwh_month"] = (
            self.future_df["lag_1"]
        )

    def test_all_forecast_reports_are_saved(self):

        with tempfile.TemporaryDirectory() as temp_dir:

            reports_dir = Path(temp_dir)

            result = save_forecast_reports(
                self.future_df,
                reports_dir,
                "Last-Month Naive Forecast"
            )

            self.assertTrue(
                result["device_output"].exists()
            )

            self.assertTrue(
                result["household_output"].exists()
            )

            self.assertTrue(
                result["detailed_output"].exists()
            )

            self.assertTrue(
                result["model_output"].exists()
            )

    def test_forecast_summary_is_correct(self):

        with tempfile.TemporaryDirectory() as temp_dir:

            result = save_forecast_reports(
                self.future_df,
                Path(temp_dir),
                "Last-Month Naive Forecast"
            )

            expected_total = (
                self.future_df["forecast_kwh_month"].sum()
            )

            self.assertAlmostEqual(
                result["total_consumption"],
                expected_total
            )

            self.assertEqual(
                result["number_of_houses"],
                2
            )

            self.assertEqual(
                result["number_of_devices"],
                len(APPROVED_DEVICES)
            )

            self.assertAlmostEqual(
                result["average_per_house"],
                expected_total / 2
            )

    def test_saved_report_totals_are_consistent(self):

        with tempfile.TemporaryDirectory() as temp_dir:

            reports_dir = Path(temp_dir)

            result = save_forecast_reports(
                self.future_df,
                reports_dir,
                "Last-Month Naive Forecast"
            )

            device_df = pd.read_csv(
                result["device_output"],
                index_col=0
            )

            household_df = pd.read_csv(
                result["household_output"]
            )

            detailed_df = pd.read_csv(
                result["detailed_output"]
            )

            detailed_total = (
                detailed_df["forecast_kwh_month"].sum()
            )

            device_total = (
                device_df["forecast_kwh_month"].sum()
            )

            household_total = (
                household_df["forecast_kwh_month"].sum()
            )

            self.assertAlmostEqual(
                detailed_total,
                device_total,
                places=5
            )

            self.assertAlmostEqual(
                detailed_total,
                household_total,
                places=5
            )


# =========================================================
# 11. RUN TESTS
# =========================================================

if __name__ == "__main__":
    unittest.main()

