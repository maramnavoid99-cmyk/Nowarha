
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

REQUIRED_COLUMNS = [
    "house_id",
    "device",
    "watt",
    "hours_day",
    "kwh_month"
]

NUMERIC_COLUMNS = [
    "house_id",
    "watt",
    "hours_day",
    "kwh_month"
]

TEST_SIZE = 0.2
RANDOM_STATE = 42


# ==========================================
# 1. TRAIN PREDICTION MODEL
# ==========================================

def train_prediction_model(df):

    print("\n===== MONTHLY CONSUMPTION ESTIMATION =====")

    # ==========================================
    # INPUT VALIDATION
    # ==========================================

    if not isinstance(df, pd.DataFrame):

        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df.empty:

        raise ValueError(
            "Cannot train a model using an empty dataset."
        )

    original_records = len(df)

    data = df[REQUIRED_COLUMNS].copy()

    # ==========================================
    # DATA TYPE VALIDATION
    # ==========================================

    for column in NUMERIC_COLUMNS:

        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    data["device"] = (
        data["device"]
        .astype("string")
        .str.strip()
    )

    # Identify missing or invalid values
    missing_mask = (
        data[REQUIRED_COLUMNS].isna().any(axis=1)
    )

    # Identify infinite numeric values
    finite_mask = pd.Series(
        np.isfinite(
            data[NUMERIC_COLUMNS].to_numpy(dtype=float)
        ).all(axis=1),
        index=data.index
    )

    # Validate numerical ranges
    invalid_range_mask = (
        (data["house_id"] <= 0)
        | (data["house_id"] % 1 != 0)
        | (data["watt"] <= 0)
        | (data["hours_day"] < 0)
        | (data["hours_day"] > 24)
        | (data["kwh_month"] < 0)
    )

    # Validate device names
    invalid_device_mask = (
        data["device"].isna()
        | (data["device"] == "")
    )

    invalid_mask = (
        missing_mask
        | ~finite_mask
        | invalid_range_mask
        | invalid_device_mask
    )

    excluded_records = int(invalid_mask.sum())

    # Keep only valid records
    data = data.loc[~invalid_mask].copy()

    valid_records = len(data)

    print("\n===== DATA VALIDATION =====")
    print("Original Records:", original_records)
    print("Valid Records:", valid_records)
    print("Excluded Invalid Records:", excluded_records)

    if len(data) < 2:

        raise ValueError(
            "Not enough valid records to train the model."
        )

    # ==========================================
    # DUPLICATE VALIDATION
    # ==========================================

    duplicate_mask = data.duplicated(
        subset=["house_id", "device"],
        keep=False
    )

    duplicate_count = int(duplicate_mask.sum())

    print("Duplicate Household-Device Records:", duplicate_count)

    if duplicate_count > 0:

        raise ValueError(
            "Duplicate household-device records found. "
            "Resolve duplicates before model training."
        )

    # ==========================================
    # HOUSEHOLD VALIDATION
    # ==========================================

    number_of_houses = data["house_id"].nunique()

    print("Valid Households:", number_of_houses)

    if number_of_houses < 2:

        raise ValueError(
            "At least two different houses are required "
            "for group-based splitting."
        )

    # ==========================================
    # FEATURE ENGINEERING
    # ==========================================

    data["watt_hours"] = (
        data["watt"] * data["hours_day"]
    )

    X = data[
        ["device", "watt_hours"]
    ]

    y = data["kwh_month"]

    groups = data["house_id"]

    # ==========================================
    # SPLIT DATA BY HOUSEHOLD
    # ==========================================

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    train_indices, test_indices = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_indices]
    X_test = X.iloc[test_indices]

    y_train = y.iloc[train_indices]
    y_test = y.iloc[test_indices]

    train_households = groups.iloc[
        train_indices
    ].nunique()

    test_households = groups.iloc[
        test_indices
    ].nunique()

    print("\n===== DATA SPLITTING =====")

    print("Training Records:", len(X_train))
    print("Testing Records:", len(X_test))

    print("Training Houses:", train_households)
    print("Testing Houses:", test_households)

    # Verify no household overlap
    train_house_ids = set(
        groups.iloc[train_indices].unique()
    )

    test_house_ids = set(
        groups.iloc[test_indices].unique()
    )

    if train_house_ids.intersection(test_house_ids):

        raise RuntimeError(
            "Household leakage detected between training "
            "and testing datasets."
        )

    # ==========================================
    # ENCODE CATEGORICAL DEVICE NAMES
    # ==========================================

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "device_encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                ["device"]
            )
        ],
        remainder="passthrough"
    )

    X_train_encoded = preprocessor.fit_transform(
        X_train
    )

    X_test_encoded = preprocessor.transform(
        X_test
    )

    print("\n===== ENCODING RESULTS =====")

    print(
        "Training Shape:",
        X_train_encoded.shape
    )

    print(
        "Testing Shape:",
        X_test_encoded.shape
    )

    # ==========================================
    # MODEL TRAINING
    # ==========================================

    model = LinearRegression()

    model.fit(
        X_train_encoded,
        y_train
    )

    print("\nModel Training Completed Successfully!")

    # ==========================================
    # GENERATE PREDICTIONS
    # ==========================================

    predictions = model.predict(
        X_test_encoded
    )

    # ==========================================
    # MODEL EVALUATION
    # ==========================================

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    mse = mean_squared_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(mse)

    r2 = (
        r2_score(y_test, predictions)
        if len(y_test) >= 2
        else float("nan")
    )

    print("\n===== MODEL EVALUATION =====")

    print(f"MAE: {mae:.6f}")
    print(f"MSE: {mse:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print(f"R2 Score: {r2:.6f}")

    # ==========================================
    # MODEL LIMITATIONS
    # ==========================================

    print(
        "\nIMPORTANT MODEL LIMITATION:"
    )

    print(
        "The target monthly consumption is calculated "
        "from device power and daily operating hours."
    )

    print(
        "Therefore, the model learns a mathematical "
        "relationship already present in the dataset."
    )

    print(
        "These evaluation results do not demonstrate "
        "future forecasting performance or real-world "
        "generalization."
    )

    # ==========================================
    # RETURN RESULTS
    # ==========================================

    return {
        "model": model,
        "preprocessor": preprocessor,
        "X_test": X_test,
        "y_test": y_test,
        "predictions": predictions,
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "r2": r2,
        "original_records": original_records,
        "valid_records": valid_records,
        "excluded_records": excluded_records,
        "train_households": train_households,
        "test_households": test_households
    }

