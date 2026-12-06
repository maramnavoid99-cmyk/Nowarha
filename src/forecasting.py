
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.historical_data import APPROVED_DEVICES


# =========================================================
# 1. CONFIGURATION
# =========================================================

RANDOM_STATE = 42

TRAIN_END_DATE = pd.Timestamp("2026-08-01")
TEST_START_DATE = pd.Timestamp("2026-09-01")
TEST_END_DATE = pd.Timestamp("2026-11-01")

REQUIRED_COLUMNS = [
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

NUMERIC_COLUMNS = [
    "year",
    "month",
    "house_id",
    "watt",
    "hours_day",
    "kwh_month"
]

FEATURE_COLUMNS = [
    "device",
    "watt",
    "lag_1",
    "lag_2",
    "rolling_mean_3",
    "month_sin",
    "month_cos"
]

TARGET_COLUMN = "kwh_month"


# =========================================================
# 2. VALIDATE HISTORICAL DATA
# =========================================================

def validate_historical_data(df):
    """
    Validate the historical dataset before feature creation,
    model training, evaluation, or forecasting.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Historical data must be a pandas DataFrame."
        )

    if df.empty:
        raise ValueError(
            "Historical dataset is empty."
        )

    # Check duplicate column names before accessing columns.
    if df.columns.duplicated().any():
        raise ValueError(
            "Duplicate column names were found."
        )

    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df = df.copy()

    # Normalize device names.
    df["device"] = (
        df["device"]
        .astype("string")
        .str.strip()
    )

    if (
        df["device"].isna().any()
        or (df["device"] == "").any()
    ):
        raise ValueError(
            "Missing or empty device names were found."
        )

    # Convert dates.
    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    if df["date"].isna().any():
        raise ValueError(
            "Invalid or missing dates were found."
        )

    if not df["date"].dt.day.eq(1).all():
        raise ValueError(
            "Historical dates must represent the first day of each month."
        )

    # Convert numeric columns.
    for column in NUMERIC_COLUMNS:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        if df[column].isna().any():
            raise ValueError(
                f"Missing or invalid numeric values in '{column}'."
            )

        if not np.isfinite(
            df[column].to_numpy(dtype=float)
        ).all():
            raise ValueError(
                f"Infinite values found in '{column}'."
            )

    # Integer validation.
    integer_columns = [
        "year",
        "month",
        "house_id"
    ]

    for column in integer_columns:

        if not np.equal(
            df[column],
            np.floor(df[column])
        ).all():

            raise ValueError(
                f"Column '{column}' must contain integer values."
            )

    df["year"] = df["year"].astype(int)
    df["month"] = df["month"].astype(int)
    df["house_id"] = df["house_id"].astype(int)

    if (df["house_id"] <= 0).any():
        raise ValueError(
            "House IDs must be positive integers."
        )

    if not df["month"].between(1, 12).all():
        raise ValueError(
            "Month values must be between 1 and 12."
        )

    if not df["year"].gt(0).all():
        raise ValueError(
            "Year values must be positive."
        )

    # Check year/month consistency.
    date_consistency = (
        (df["year"] == df["date"].dt.year)
        &
        (df["month"] == df["date"].dt.month)
    )

    if not date_consistency.all():
        raise ValueError(
            "Year/month columns do not match the date column."
        )

    # Check approved devices.
    unknown_devices = (
        set(df["device"].unique())
        -
        set(APPROVED_DEVICES.keys())
    )

    if unknown_devices:
        raise ValueError(
            f"Unknown devices found: {sorted(unknown_devices)}"
        )

    # Validate wattage.
    expected_watt = df["device"].map(
        APPROVED_DEVICES
    )

    incorrect_watt = (
        df["watt"] != expected_watt
    )

    if incorrect_watt.any():
        raise ValueError(
            "Incorrect wattage values were found for approved devices."
        )

    if (df["watt"] <= 0).any():
        raise ValueError(
            "Wattage must be greater than zero."
        )

    # Validate operating hours.
    if not df["hours_day"].between(0, 24).all():
        raise ValueError(
            "Daily operating hours must be between 0 and 24."
        )

    # Validate consumption.
    if (df["kwh_month"] < 0).any():
        raise ValueError(
            "Monthly consumption cannot be negative."
        )

    # Validate data source.
    valid_sources = (
        df["data_source"]
        .astype(str)
        .str.strip()
        .str.lower()
        .eq("synthetic")
    )

    if not valid_sources.all():
        raise ValueError(
            "All historical records must be labeled as synthetic."
        )

    # Check duplicate records.
    duplicate_columns = [
        "date",
        "house_id",
        "device"
    ]

    if df.duplicated(duplicate_columns).any():
        raise ValueError(
            "Duplicate date-house-device records were found."
        )

    # Check complete monthly sequence.
    months = pd.DatetimeIndex(
        sorted(df["date"].unique())
    )

    if len(months) < 4:
        raise ValueError(
            "At least four consecutive months are required."
        )

    expected_months = pd.date_range(
        start=months.min(),
        end=months.max(),
        freq="MS"
    )

    if not months.equals(expected_months):
        raise ValueError(
            "Missing or non-consecutive months were found."
        )

    # Check expected device categories.
    actual_devices = set(
        df["device"].unique()
    )

    expected_devices = set(
        APPROVED_DEVICES.keys()
    )

    if actual_devices != expected_devices:
        raise ValueError(
            "Historical data must contain all approved device categories."
        )

    # Check complete household-device coverage.
    pairs = df[
        ["house_id", "device"]
    ].drop_duplicates()

    all_pairs = set(
        zip(
            pairs["house_id"],
            pairs["device"]
        )
    )

    expected_records = (
        len(all_pairs) * len(expected_months)
    )

    if len(df) != expected_records:
        raise ValueError(
            "Some household-device records are missing from one or more months."
        )

    expected_households = set(
        df["house_id"].unique()
    )

    for month in expected_months:

        month_df = df[
            df["date"] == month
        ]

        month_pairs = set(
            zip(
                month_df["house_id"],
                month_df["device"]
            )
        )

        if month_pairs != all_pairs:
            raise ValueError(
                f"Incomplete household-device records in {month:%Y-%m}."
            )

        if (
            set(month_df["house_id"].unique())
            != expected_households
        ):
            raise ValueError(
                f"Incomplete household coverage in {month:%Y-%m}."
            )

        device_counts = (
            month_df.groupby("house_id")["device"]
            .nunique()
        )

        if not device_counts.eq(
            len(APPROVED_DEVICES)
        ).all():

            raise ValueError(
                f"Some households do not contain all approved devices "
                f"in {month:%Y-%m}."
            )

    # Check monthly consumption formula.
    days_per_month = df["date"].dt.days_in_month

    expected_consumption = (
        df["watt"]
        * df["hours_day"]
        * days_per_month
        / 1000
    )

    difference = (
        df["kwh_month"] - expected_consumption
    ).abs()

    if (difference > 0.02).any():
        raise ValueError(
            "Monthly consumption does not match the watt-hours formula."
        )

    return (
        df.sort_values(
            ["house_id", "device", "date"]
        )
        .reset_index(drop=True)
    )


# =========================================================
# 3. CREATE FORECASTING FEATURES
# =========================================================

def create_features(df):
    """
    Create lag, rolling average, and seasonal features.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    required = [
        "date",
        "house_id",
        "device",
        "watt",
        "month",
        "kwh_month"
    ]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing feature columns: {missing}"
        )

    df = df.copy()

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    if df["date"].isna().any():
        raise ValueError(
            "Invalid dates found during feature creation."
        )

    df = df.sort_values(
        ["house_id", "device", "date"]
    ).reset_index(drop=True)

    grouped = df.groupby(
        ["house_id", "device"],
        sort=False
    )["kwh_month"]

    df["lag_1"] = grouped.shift(1)
    df["lag_2"] = grouped.shift(2)

    df["rolling_mean_3"] = grouped.transform(
        lambda values: values.shift(1).rolling(
            window=3,
            min_periods=3
        ).mean()
    )

    df["month_sin"] = np.sin(
        2 * np.pi * df["month"] / 12
    )

    df["month_cos"] = np.cos(
        2 * np.pi * df["month"] / 12
    )

    df = df.dropna(
        subset=[
            "lag_1",
            "lag_2",
            "rolling_mean_3"
        ]
    ).copy()

    return df.reset_index(drop=True)


# =========================================================
# 4. BUILD RANDOM FOREST MODEL
# =========================================================

def build_model():

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "device_encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                ["device"]
            ),
            (
                "numeric_features",
                "passthrough",
                [
                    "watt",
                    "lag_1",
                    "lag_2",
                    "rolling_mean_3",
                    "month_sin",
                    "month_cos"
                ]
            )
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=100,
                    max_depth=18,
                    min_samples_leaf=2,
                    random_state=RANDOM_STATE,
                    n_jobs=-1
                )
            )
        ]
    )

    return model


# =========================================================
# 5. CALCULATE MODEL METRICS
# =========================================================

def calculate_metrics(
    y_true,
    predictions,
    model_name
):

    y_true = np.asarray(
        y_true,
        dtype=float
    )

    predictions = np.asarray(
        predictions,
        dtype=float
    )

    if len(y_true) != len(predictions):
        raise ValueError(
            "Actual and predicted values have different lengths."
        )

    if len(y_true) == 0:
        raise ValueError(
            "Cannot evaluate an empty dataset."
        )

    if not np.isfinite(y_true).all():
        raise ValueError(
            "Actual values contain invalid numbers."
        )

    if not np.isfinite(predictions).all():
        raise ValueError(
            "Predictions contain invalid numbers."
        )

    mae = mean_absolute_error(
        y_true,
        predictions
    )

    mse = mean_squared_error(
        y_true,
        predictions
    )

    rmse = np.sqrt(mse)

    r2 = (
        r2_score(y_true, predictions)
        if len(y_true) >= 2
        else np.nan
    )

    return {
        "model": model_name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    }


# =========================================================
# 6. ONE-STEP-AHEAD EVALUATION
# =========================================================

def evaluate_one_step(
    model,
    X_test,
    y_test,
    test_df,
    reports_dir
):
    """
    Evaluate each test month using the actual previous month.
    """

    rf_predictions = model.predict(
        X_test
    )

    naive_predictions = (
        X_test["lag_1"].to_numpy()
    )

    comparison = pd.DataFrame([
        calculate_metrics(
            y_test,
            rf_predictions,
            "Random Forest"
        ),
        calculate_metrics(
            y_test,
            naive_predictions,
            "Last-Month Naive Forecast"
        )
    ])

    print(
        "\n===== ONE-STEP-AHEAD MODEL COMPARISON ====="
    )

    print(
        comparison.to_string(index=False)
    )

    best_model_name = comparison.loc[
        comparison["MAE"].idxmin(),
        "model"
    ]

    print(
        f"\nSelected model for next-month forecast: "
        f"{best_model_name}"
    )

    # Save model comparison.
    comparison.to_csv(
        reports_dir / "forecast_model_comparison.csv",
        index=False
    )

    # Save test predictions.
    test_results = test_df[
        ["date", "house_id", "device"]
    ].copy()

    test_results["actual_kwh"] = (
        y_test.to_numpy()
    )

    test_results["random_forest_prediction"] = (
        rf_predictions
    )

    test_results["naive_prediction"] = (
        naive_predictions
    )

    test_results["rf_error"] = (
        test_results["actual_kwh"]
        - test_results["random_forest_prediction"]
    ).abs()

    test_results["naive_error"] = (
        test_results["actual_kwh"]
        - test_results["naive_prediction"]
    ).abs()

    test_results.to_csv(
        reports_dir / "forecast_test_results.csv",
        index=False
    )

    # Device-level errors.
    device_errors = (
        test_results.groupby("device")
        .agg(
            rf_mae=("rf_error", "mean"),
            naive_mae=("naive_error", "mean")
        )
        .reset_index()
    )

    device_errors.to_csv(
        reports_dir / "forecast_device_errors.csv",
        index=False
    )

    print(
        "\n===== DEVICE ERROR ANALYSIS ====="
    )

    print(
        device_errors.to_string(index=False)
    )

    return (
        best_model_name,
        comparison,
        test_results
    )


# =========================================================
# 7. OPTIMIZED RECURSIVE MULTI-STEP EVALUATION
# =========================================================

def evaluate_recursive(
    model,
    historical_df,
    start_date,
    end_date,
    reports_dir
):
    """
    Evaluate recursive multi-step forecasts efficiently.

    All household-device pairs are predicted together
    once per month.

    Each model uses its own previous predictions.
    Actual test values are used only for evaluation.
    """

    start_date = pd.Timestamp(
        start_date
    ).replace(day=1)

    end_date = pd.Timestamp(
        end_date
    ).replace(day=1)

    if start_date > end_date:
        raise ValueError(
            "Start date cannot be after end date."
        )

    required_columns = [
        "date",
        "house_id",
        "device",
        "watt",
        "kwh_month"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in historical_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing recursive evaluation columns: {missing_columns}"
        )

    df = historical_df.copy()

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    if df["date"].isna().any():
        raise ValueError(
            "Invalid dates found during recursive evaluation."
        )

    # -----------------------------------------------------
    # 1. Prepare household-device pairs
    # -----------------------------------------------------

    pair_meta = (
        df[
            ["house_id", "device", "watt"]
        ]
        .drop_duplicates(
            ["house_id", "device"]
        )
        .sort_values(
            ["house_id", "device"]
        )
        .reset_index(drop=True)
    )

    if pair_meta.empty:
        raise ValueError(
            "No household-device pairs found."
        )

    pair_index = pd.MultiIndex.from_frame(
        pair_meta[
            ["house_id", "device"]
        ]
    )

    # -----------------------------------------------------
    # 2. Build monthly consumption matrix
    # -----------------------------------------------------

    consumption_matrix = df.pivot(
        index="date",
        columns=["house_id", "device"],
        values="kwh_month"
    )

    consumption_matrix = (
        consumption_matrix
        .sort_index()
        .reindex(columns=pair_index)
    )

    if consumption_matrix.isna().any().any():
        raise ValueError(
            "Missing household-device consumption values "
            "were found in the monthly matrix."
        )

    # -----------------------------------------------------
    # 3. Prepare initial history
    # -----------------------------------------------------

    historical_matrix = consumption_matrix.loc[
        consumption_matrix.index < start_date
    ]

    if len(historical_matrix) < 3:
        raise ValueError(
            "At least three months of history are required "
            "before recursive evaluation."
        )

    initial_history = historical_matrix.tail(3)

    # Random Forest history.
    rf_lag_1 = (
        initial_history.iloc[-1]
        .to_numpy(dtype=float)
    )

    rf_lag_2 = (
        initial_history.iloc[-2]
        .to_numpy(dtype=float)
    )

    rf_lag_3 = (
        initial_history.iloc[-3]
        .to_numpy(dtype=float)
    )

    # Naive history.
    naive_lag_1 = rf_lag_1.copy()

    # -----------------------------------------------------
    # 4. Prepare evaluation months
    # -----------------------------------------------------

    evaluation_months = pd.date_range(
        start=start_date,
        end=end_date,
        freq="MS"
    )

    missing_test_months = [
        month
        for month in evaluation_months
        if month not in consumption_matrix.index
    ]

    if missing_test_months:
        raise ValueError(
            "Missing actual test months: "
            f"{[month.strftime('%Y-%m') for month in missing_test_months]}"
        )

    all_results = []

    print(
        "\nStarting optimized recursive evaluation..."
    )

    # -----------------------------------------------------
    # 5. Recursive monthly predictions
    # -----------------------------------------------------

    for month_date in evaluation_months:

        number_of_pairs = len(pair_meta)

        # Build features for all pairs together.
        features = pd.DataFrame({
            "device": pair_meta["device"].to_numpy(),
            "watt": pair_meta["watt"].to_numpy(),
            "lag_1": rf_lag_1,
            "lag_2": rf_lag_2,
            "rolling_mean_3": (
                rf_lag_1 +
                rf_lag_2 +
                rf_lag_3
            ) / 3,
            "month_sin": np.full(
                number_of_pairs,
                np.sin(
                    2 * np.pi * month_date.month / 12
                )
            ),
            "month_cos": np.full(
                number_of_pairs,
                np.cos(
                    2 * np.pi * month_date.month / 12
                )
            )
        })

        # Validate generated features.
        if features.empty:
            raise ValueError(
                "No features generated for recursive evaluation."
            )

        if not np.isfinite(
            features[
                [
                    "watt",
                    "lag_1",
                    "lag_2",
                    "rolling_mean_3",
                    "month_sin",
                    "month_cos"
                ]
            ].to_numpy(dtype=float)
        ).all():

            raise ValueError(
                f"Invalid recursive features for {month_date:%Y-%m}."
            )

        # One prediction call for all household-device pairs.
        rf_predictions = np.maximum(
            model.predict(features),
            0.0
        )

        if len(rf_predictions) != number_of_pairs:
            raise ValueError(
                "Random Forest returned an unexpected number of predictions."
            )

        # Naive model uses its own previous prediction.
        naive_predictions = np.maximum(
            naive_lag_1.copy(),
            0.0
        )

        # Actual values are used only for evaluation.
        actual_values = (
            consumption_matrix.loc[month_date]
            .to_numpy(dtype=float)
        )

        if not np.isfinite(actual_values).all():
            raise ValueError(
                f"Invalid actual values in {month_date:%Y-%m}."
            )

        # Store monthly results.
        month_results = pair_meta[
            ["house_id", "device"]
        ].copy()

        month_results["date"] = month_date

        month_results["actual_kwh"] = (
            actual_values
        )

        month_results["random_forest_prediction"] = (
            rf_predictions
        )

        month_results["naive_prediction"] = (
            naive_predictions
        )

        all_results.append(
            month_results
        )

        # Update Random Forest history using RF predictions.
        rf_lag_3 = rf_lag_2
        rf_lag_2 = rf_lag_1
        rf_lag_1 = rf_predictions

        # Update Naive history using Naive predictions.
        naive_lag_1 = naive_predictions

        print(
            f"Completed recursive evaluation for "
            f"{month_date:%Y-%m}"
        )

    # -----------------------------------------------------
    # 6. Combine results
    # -----------------------------------------------------

    results = pd.concat(
        all_results,
        ignore_index=True
    )

    results["rf_error"] = (
        results["actual_kwh"]
        - results["random_forest_prediction"]
    ).abs()

    results["naive_error"] = (
        results["actual_kwh"]
        - results["naive_prediction"]
    ).abs()

    # -----------------------------------------------------
    # 7. Compare models
    # -----------------------------------------------------

    comparison = pd.DataFrame([
        calculate_metrics(
            results["actual_kwh"],
            results["random_forest_prediction"],
            "Random Forest"
        ),
        calculate_metrics(
            results["actual_kwh"],
            results["naive_prediction"],
            "Last-Month Naive Forecast"
        )
    ])

    print(
        "\n===== RECURSIVE MULTI-STEP COMPARISON ====="
    )

    print(
        comparison.to_string(index=False)
    )

    # -----------------------------------------------------
    # 8. Save reports
    # -----------------------------------------------------

    reports_dir = Path(reports_dir)

    reports_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(
        reports_dir / "forecast_recursive_test_results.csv",
        index=False
    )

    comparison.to_csv(
        reports_dir / "forecast_recursive_model_comparison.csv",
        index=False
    )

    print(
        "\nRecursive evaluation reports saved successfully."
    )

    return comparison, results


# =========================================================
# 8. PREPARE FUTURE DATA
# =========================================================

def prepare_future_data(df):
    """
    Prepare next-month features using the latest actual
    historical consumption for each household-device pair.
    """

    df = df.copy()

    latest_date = df["date"].max()

    future_date = (
        latest_date + pd.DateOffset(months=1)
    ).replace(day=1)

    future_rows = []

    for (house_id, device), group in df.groupby(
        ["house_id", "device"],
        sort=True
    ):

        group = group.sort_values("date")

        if group["date"].max() != latest_date:
            raise ValueError(
                f"Missing latest-month data for "
                f"house {house_id}, device {device}."
            )

        previous_values = (
            group["kwh_month"].to_numpy(dtype=float)
        )

        if len(previous_values) < 3:
            raise ValueError(
                f"Insufficient history for house {house_id}, "
                f"device {device}."
            )

        last_row = group.iloc[-1]

        future_rows.append({
            "date": future_date,
            "year": future_date.year,
            "month": future_date.month,
            "house_id": house_id,
            "device": device,
            "watt": last_row["watt"],
            "lag_1": previous_values[-1],
            "lag_2": previous_values[-2],
            "rolling_mean_3": np.mean(
                previous_values[-3:]
            ),
            "month_sin": np.sin(
                2 * np.pi * future_date.month / 12
            ),
            "month_cos": np.cos(
                2 * np.pi * future_date.month / 12
            )
        })

    future_df = pd.DataFrame(
        future_rows
    )

    if future_df.empty:
        raise ValueError(
            "No future records could be prepared."
        )

    if future_df.duplicated(
        ["house_id", "device"]
    ).any():

        raise ValueError(
            "Duplicate household-device future records were generated."
        )

    return future_df


# =========================================================
# 9. VALIDATE FUTURE FORECAST
# =========================================================

def validate_future_forecast(
    future_df,
    historical_df
):
    """
    Validate forecast coverage, values, and aggregation readiness.
    """

    if future_df.empty:
        raise ValueError(
            "Future forecast is empty."
        )

    required = [
        "date",
        "house_id",
        "device",
        "watt",
        "forecast_kwh_month"
    ]

    missing = [
        column for column in required
        if column not in future_df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing forecast columns: {missing}"
        )

    if future_df.duplicated(
        ["house_id", "device"]
    ).any():

        raise ValueError(
            "Duplicate forecast household-device records."
        )

    forecast_values = pd.to_numeric(
        future_df["forecast_kwh_month"],
        errors="coerce"
    ).to_numpy(dtype=float)

    if not np.isfinite(forecast_values).all():
        raise ValueError(
            "Forecast contains missing or infinite values."
        )

    if (forecast_values < 0).any():
        raise ValueError(
            "Forecast consumption cannot be negative."
        )

    expected_pairs = set(
        zip(
            historical_df["house_id"],
            historical_df["device"]
        )
    )

    actual_pairs = set(
        zip(
            future_df["house_id"],
            future_df["device"]
        )
    )

    if actual_pairs != expected_pairs:
        raise ValueError(
            "Forecast does not cover all historical household-device pairs."
        )

    if future_df["date"].nunique() != 1:
        raise ValueError(
            "Forecast records must all belong to one future month."
        )

    expected_households = (
        historical_df["house_id"].nunique()
    )

    expected_devices = (
        historical_df["device"].nunique()
    )

    if (
        future_df["house_id"].nunique()
        != expected_households
    ):
        raise ValueError(
            "Forecast household count does not match historical data."
        )

    if (
        future_df["device"].nunique()
        != expected_devices
    ):
        raise ValueError(
            "Forecast device count does not match historical data."
        )

    return True


# =========================================================
# 10. SAVE FORECAST REPORTS
# =========================================================

def save_forecast_reports(
    future_df,
    reports_dir,
    selected_model
):
    """
    Save device, household, detailed, and summary forecasts.
    """

    future_date = pd.Timestamp(
        future_df["date"].iloc[0]
    )

    month_label = future_date.strftime(
        "%Y_%m"
    )

    future_df = future_df.copy()

    future_df["selected_model"] = (
        selected_model
    )

    total_consumption = float(
        future_df["forecast_kwh_month"].sum()
    )

    number_of_houses = int(
        future_df["house_id"].nunique()
    )

    number_of_devices = int(
        future_df["device"].nunique()
    )

    if number_of_houses == 0:
        raise ValueError(
            "No households found in forecast."
        )

    average_per_house = (
        total_consumption / number_of_houses
    )

    # Device-level forecast.
    device_forecast = (
        future_df.groupby("device")[
            "forecast_kwh_month"
        ]
        .sum()
        .sort_values(ascending=False)
    )

    # Household-level forecast.
    household_forecast = (
        future_df.groupby("house_id")[
            "forecast_kwh_month"
        ]
        .sum()
        .reset_index()
    )

    # Verify aggregation consistency.
    device_total = float(
        device_forecast.sum()
    )

    household_total = float(
        household_forecast["forecast_kwh_month"].sum()
    )

    if not np.isclose(
        total_consumption,
        device_total,
        rtol=1e-9,
        atol=1e-6
    ):
        raise ValueError(
            "Device forecast total does not match overall forecast."
        )

    if not np.isclose(
        total_consumption,
        household_total,
        rtol=1e-9,
        atol=1e-6
    ):
        raise ValueError(
            "Household forecast total does not match overall forecast."
        )

    # Dynamic report names.
    device_output = (
        reports_dir /
        f"device_forecast_{month_label}.csv"
    )

    household_output = (
        reports_dir /
        f"household_forecast_{month_label}.csv"
    )

    detailed_output = (
        reports_dir /
        f"final_forecast_{month_label}.csv"
    )

    model_output = (
        reports_dir /
        "selected_forecast_model.csv"
    )

    device_forecast.to_csv(
        device_output,
        header=["forecast_kwh_month"],
        encoding="utf-8-sig"
    )

    household_forecast.to_csv(
        household_output,
        index=False,
        encoding="utf-8-sig"
    )

    future_df.to_csv(
        detailed_output,
        index=False,
        encoding="utf-8-sig"
    )

    model_info = pd.DataFrame([{
        "forecast_month": future_date.strftime("%Y-%m"),
        "selected_model": selected_model,
        "total_forecast_kwh": total_consumption,
        "average_per_house_kwh": average_per_house,
        "number_of_houses": number_of_houses,
        "number_of_devices": number_of_devices,
        "data_source": "Synthetic historical data"
    }])

    model_info.to_csv(
        model_output,
        index=False,
        encoding="utf-8-sig"
    )

    return {
        "forecast_month": future_date.strftime("%Y-%m"),
        "total_consumption": total_consumption,
        "average_per_house": average_per_house,
        "number_of_houses": number_of_houses,
        "number_of_devices": number_of_devices,
        "device_output": device_output,
        "household_output": household_output,
        "detailed_output": detailed_output,
        "model_output": model_output
    }


# =========================================================
# 11. RUN FORECASTING SYSTEM
# =========================================================

def run_forecasting():

    print(
        "\n===== NOWARHA FORECASTING SYSTEM ====="
    )

    project_dir = (
        Path(__file__).resolve().parent.parent
    )

    data_path = (
        project_dir
        / "data"
        / "synthetic_monthly_history.csv"
    )

    reports_dir = (
        project_dir / "reports"
    )

    reports_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    if not data_path.exists():
        raise FileNotFoundError(
            f"Historical dataset not found: {data_path}"
        )

    # -----------------------------------------------------
    # Load and validate data
    # -----------------------------------------------------

    raw_df = pd.read_csv(
        data_path
    )

    raw_df = validate_historical_data(
        raw_df
    )

    print(
        "\nHistorical data loaded and validated successfully!"
    )

    print(
        f"Historical period: "
        f"{raw_df['date'].min():%Y-%m} "
        f"to {raw_df['date'].max():%Y-%m}"
    )

    print(
        f"Total records: {len(raw_df):,}"
    )

    print(
        f"Number of houses: "
        f"{raw_df['house_id'].nunique():,}"
    )

    print(
        f"Number of devices: "
        f"{raw_df['device'].nunique()}"
    )

    print(
        "\nNOTE: Historical records are synthetic estimates, "
        "not real household meter readings."
    )

    # -----------------------------------------------------
    # Create features
    # -----------------------------------------------------

    feature_df = create_features(
        raw_df
    )

    # -----------------------------------------------------
    # Chronological split
    # -----------------------------------------------------

    train_df = feature_df[
        feature_df["date"] <= TRAIN_END_DATE
    ].copy()

    test_df = feature_df[
        feature_df["date"].between(
            TEST_START_DATE,
            TEST_END_DATE
        )
    ].copy()

    if train_df.empty or test_df.empty:
        raise ValueError(
            "Training or testing data is empty. "
            "Check the historical date range."
        )

    # Ensure expected test months exist.
    actual_test_months = pd.DatetimeIndex(
        sorted(test_df["date"].unique())
    )

    expected_test_months = pd.date_range(
        start=TEST_START_DATE,
        end=TEST_END_DATE,
        freq="MS"
    )

    if not actual_test_months.equals(
        expected_test_months
    ):
        raise ValueError(
            "The expected September-November test period is incomplete."
        )

    X_train = train_df[
        FEATURE_COLUMNS
    ]

    y_train = train_df[
        TARGET_COLUMN
    ]

    X_test = test_df[
        FEATURE_COLUMNS
    ]

    y_test = test_df[
        TARGET_COLUMN
    ]

    print(
        "\n===== DATA SPLIT ====="
    )

    print(
        f"Training period: "
        f"{train_df['date'].min():%Y-%m} "
        f"to {train_df['date'].max():%Y-%m}"
    )

    print(
        f"Testing period: "
        f"{test_df['date'].min():%Y-%m} "
        f"to {test_df['date'].max():%Y-%m}"
    )

    print(
        f"Training records: {len(X_train):,}"
    )

    print(
        f"Testing records: {len(X_test):,}"
    )

    # -----------------------------------------------------
    # Train model
    # -----------------------------------------------------

    print(
        "\nTraining Random Forest model..."
    )

    model = build_model()

    model.fit(
        X_train,
        y_train
    )

    print(
        "Model training completed!"
    )

    # -----------------------------------------------------
    # One-step evaluation
    # -----------------------------------------------------

    (
        best_model_name,
        one_step_comparison,
        one_step_results
    ) = evaluate_one_step(
        model,
        X_test,
        y_test,
        test_df,
        reports_dir
    )

    # -----------------------------------------------------
    # Recursive evaluation
    # -----------------------------------------------------

    recursive_comparison, recursive_results = (
        evaluate_recursive(
            model,
            raw_df,
            TEST_START_DATE,
            TEST_END_DATE,
            reports_dir
        )
    )

    print(
        "\nModel selection is based on one-step MAE because "
        "the next-month forecast uses the latest actual month."
    )

    # -----------------------------------------------------
    # Prepare next-month forecast
    # -----------------------------------------------------

    future_df = prepare_future_data(
        raw_df
    )

    future_features = future_df[
        FEATURE_COLUMNS
    ]

    if best_model_name == "Random Forest":

        future_predictions = model.predict(
            future_features
        )

    else:

        # Last-Month Naive Forecast.
        future_predictions = (
            future_df["lag_1"].to_numpy()
        )

    future_df["forecast_kwh_month"] = np.maximum(
        future_predictions,
        0
    )

    # -----------------------------------------------------
    # Validate future predictions
    # -----------------------------------------------------

    validate_future_forecast(
        future_df,
        raw_df
    )

    # -----------------------------------------------------
    # Save reports
    # -----------------------------------------------------

    report_summary = save_forecast_reports(
        future_df,
        reports_dir,
        best_model_name
    )

    # -----------------------------------------------------
    # Print final results
    # -----------------------------------------------------

    print(
        "\n===== FUTURE FORECAST ====="
    )

    print(
        f"Forecast month: "
        f"{report_summary['forecast_month']}"
    )

    print(
        f"Selected model: {best_model_name}"
    )

    print(
        f"Number of houses: "
        f"{report_summary['number_of_houses']:,}"
    )

    print(
        f"Number of devices: "
        f"{report_summary['number_of_devices']}"
    )

    print(
        f"Total predicted consumption: "
        f"{report_summary['total_consumption']:,.2f} kWh"
    )

    print(
        f"Average consumption per house: "
        f"{report_summary['average_per_house']:,.2f} kWh"
    )

    print(
        "\nTop 5 devices by predicted consumption:"
    )

    print(
        future_df.groupby("device")[
            "forecast_kwh_month"
        ]
        .sum()
        .sort_values(ascending=False)
        .head(5)
    )

    print(
        "\n===== FILES SAVED ====="
    )

    print(
        reports_dir / "forecast_model_comparison.csv"
    )

    print(
        reports_dir / "forecast_test_results.csv"
    )

    print(
        reports_dir / "forecast_device_errors.csv"
    )

    print(
        reports_dir / "forecast_recursive_model_comparison.csv"
    )

    print(
        reports_dir / "forecast_recursive_test_results.csv"
    )

    print(
        report_summary["device_output"]
    )

    print(
        report_summary["household_output"]
    )

    print(
        report_summary["detailed_output"]
    )

    print(
        report_summary["model_output"]
    )

    print(
        "\nForecasting completed successfully!"
    )

    return {
        "model": model,
        "selected_model": best_model_name,
        "one_step_comparison": one_step_comparison,
        "recursive_comparison": recursive_comparison,
        "one_step_results": one_step_results,
        "recursive_results": recursive_results,
        "future_forecast": future_df,
        "report_summary": report_summary
    }


# =========================================================
# 12. EXECUTE
# =========================================================

if __name__ == "__main__":
    run_forecasting()

