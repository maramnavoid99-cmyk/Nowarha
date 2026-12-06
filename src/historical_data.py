
from pathlib import Path

import numpy as np
import pandas as pd


# ==========================================
# 1. Configuration
# ==========================================

RANDOM_SEED = 42

REQUIRED_COLUMNS = [
    "house_id",
    "device",
    "watt",
    "hours_day"
]

NUMERIC_COLUMNS = [
    "house_id",
    "watt",
    "hours_day"
]

APPROVED_DEVICES = {
    "تكييف": 1250,
    "سخان مياه": 3000,
    "ثلاجة": 550,
    "تلفزيون": 200,
    "غسالة": 700,
    "غلاية مياه": 2250,
    "مروحة": 80,
    "إضاءة": 100,
    "مكواة": 800,
    "ميكروويف": 1000
}

START_DATE = "2025-12-01"
END_DATE = "2026-11-01"

EXPECTED_MONTHS = 12
DAYS_PER_MONTH = 30


# ==========================================
# 2. Seasonal Consumption Factors
# ==========================================

# These factors are assumptions used for synthetic
# seasonal simulation, not measured real-world values.

SEASONAL_FACTORS = {
    "تكييف": {
        1: 0.35, 2: 0.35, 3: 0.45,
        4: 0.60, 5: 0.80, 6: 1.00,
        7: 1.10, 8: 1.10, 9: 0.90,
        10: 0.65, 11: 0.45, 12: 0.35
    },

    "مروحة": {
        1: 0.20, 2: 0.20, 3: 0.30,
        4: 0.50, 5: 0.75, 6: 1.00,
        7: 1.10, 8: 1.10, 9: 0.85,
        10: 0.50, 11: 0.30, 12: 0.20
    },

    "سخان مياه": {
        1: 1.10, 2: 1.10, 3: 0.95,
        4: 0.80, 5: 0.60, 6: 0.40,
        7: 0.35, 8: 0.35, 9: 0.50,
        10: 0.75, 11: 1.00, 12: 1.10
    }
}


# ==========================================
# 3. Load and Validate Original Data
# ==========================================

def load_and_validate_source_data(input_file):

    if not input_file.exists():
        raise FileNotFoundError(
            f"Original dataset not found: {input_file}"
        )

    try:
        df = pd.read_csv(input_file)

    except (
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        UnicodeDecodeError,
        OSError
    ) as error:

        raise ValueError(
            f"Could not read original dataset: {error}"
        ) from error

    if df.empty:
        raise ValueError(
            "Original dataset is empty."
        )

    if not df.columns.is_unique:
        raise ValueError(
            "Original dataset contains duplicate column names."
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

    df = df[REQUIRED_COLUMNS].copy()

    # Normalize device names.
    df["device"] = (
        df["device"]
        .astype("string")
        .str.strip()
    )

    if df["device"].isnull().any():
        raise ValueError(
            "Device names contain missing values."
        )

    if (df["device"] == "").any():
        raise ValueError(
            "Device names cannot be empty."
        )

    # Convert numeric columns.
    for column in NUMERIC_COLUMNS:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Reject missing or non-numeric values.
    if df[REQUIRED_COLUMNS].isnull().any().any():
        raise ValueError(
            "Original dataset contains missing or invalid required values."
        )

    # Reject infinite values.
    numeric_values = df[NUMERIC_COLUMNS].to_numpy(
        dtype=float
    )

    if not np.isfinite(numeric_values).all():
        raise ValueError(
            "Original dataset contains infinite numeric values."
        )

    # House IDs must be positive integers.
    if (
        (df["house_id"] <= 0).any()
        or (df["house_id"] % 1 != 0).any()
    ):
        raise ValueError(
            "House IDs must be positive integers."
        )

    df["house_id"] = df["house_id"].astype(int)

    # Device names must be approved.
    unknown_devices = sorted(
        set(df["device"]) - set(APPROVED_DEVICES)
    )

    if unknown_devices:
        raise ValueError(
            f"Unknown device categories: {unknown_devices}"
        )

    # Device power must match the approved power.
    expected_watt = df["device"].map(APPROVED_DEVICES)

    incorrect_power = (
        df["watt"] != expected_watt
    )

    if incorrect_power.any():
        invalid_records = df.loc[
            incorrect_power,
            ["house_id", "device", "watt"]
        ]

        raise ValueError(
            "Incorrect device power values were found:\n"
            f"{invalid_records.head(10)}"
        )

    if (df["watt"] <= 0).any():
        raise ValueError(
            "Device power must be positive."
        )

    # Daily operating hours must be between 0 and 24.
    if not df["hours_day"].between(0, 24).all():
        raise ValueError(
            "Daily operating hours must be between 0 and 24."
        )

    # Each household must have only one record per device.
    duplicate_records = df.duplicated(
        subset=["house_id", "device"],
        keep=False
    )

    if duplicate_records.any():
        raise ValueError(
            "Duplicate household-device records were found:\n"
            f"{df.loc[duplicate_records].head(10)}"
        )

    # Reset index to guarantee safe positional access.
    df = df.reset_index(drop=True)

    # Every household must contain all approved devices.
    expected_device_count = len(APPROVED_DEVICES)

    devices_per_house = (
        df.groupby("house_id")["device"]
        .nunique()
    )

    incomplete_houses = devices_per_house[
        devices_per_house != expected_device_count
    ]

    if not incomplete_houses.empty:
        raise ValueError(
            "Some households do not contain all approved devices. "
            f"Affected households: {incomplete_houses.index.tolist()[:10]}"
        )

    if len(devices_per_house) == 0:
        raise ValueError(
            "No valid households were found."
        )

    return df


# ==========================================
# 4. Generate Historical Records
# ==========================================

def generate_monthly_records(df, months):

    rng = np.random.default_rng(RANDOM_SEED)

    # One stable factor per household-device record.
    # The same factor is reused across all months.
    household_factors = rng.uniform(
        0.90,
        1.10,
        size=len(df)
    )

    monthly_records = []

    for month_date in months:

        month_number = month_date.month

        days_in_month = month_date.days_in_month

        # Monthly random variation.
        monthly_noise = rng.uniform(
            0.97,
            1.03,
            size=len(df)
        )

        for position, row in enumerate(
            df.itertuples(index=False)
        ):

            device = row.device

            base_hours = float(row.hours_day)

            watt = int(row.watt)

            house_id = int(row.house_id)

            seasonal_factor = SEASONAL_FACTORS.get(
                device,
                {}
            ).get(month_number, 1.0)

            adjusted_hours = (
                base_hours
                * seasonal_factor
                * household_factors[position]
                * monthly_noise[position]
            )

            # Daily usage cannot exceed 24 hours.
            adjusted_hours = float(
                np.clip(adjusted_hours, 0, 24)
            )

            # Round operating hours BEFORE calculating consumption.
            rounded_hours = round(
                adjusted_hours,
                3
            )

            # Calculate monthly consumption using saved hours.
            monthly_kwh = (
                watt
                * rounded_hours
                * days_in_month
                / 1000
            )

            monthly_records.append({
                "date": month_date,
                "year": month_date.year,
                "month": month_number,
                "house_id": house_id,
                "device": device,
                "watt": watt,
                "hours_day": rounded_hours,
                "kwh_month": round(monthly_kwh, 3),
                "data_source": "synthetic"
            })

    return pd.DataFrame(monthly_records)


# ==========================================
# 5. Validate Generated Historical Data
# ==========================================

def validate_historical_data(
    historical_df,
    source_df,
    months
):

    required_output_columns = [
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

    missing_columns = [
        column
        for column in required_output_columns
        if column not in historical_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Generated data is missing columns: {missing_columns}"
        )

    if historical_df.empty:
        raise ValueError(
            "Generated historical dataset is empty."
        )

    if historical_df[required_output_columns].isnull().any().any():
        raise ValueError(
            "Generated historical dataset contains missing values."
        )

    numeric_columns = [
        "year",
        "month",
        "house_id",
        "watt",
        "hours_day",
        "kwh_month"
    ]

    numeric_values = historical_df[
        numeric_columns
    ].to_numpy(dtype=float)

    if not np.isfinite(numeric_values).all():
        raise ValueError(
            "Generated historical dataset contains infinite values."
        )

    # Verify monthly period.
    actual_months = pd.DatetimeIndex(
        historical_df["date"].unique()
    ).sort_values()

    if not actual_months.equals(
        pd.DatetimeIndex(months)
    ):
        raise ValueError(
            "Generated historical data has missing or unexpected months."
        )

    # Verify one record per house-device-month.
    duplicate_records = historical_df.duplicated(
        subset=["date", "house_id", "device"]
    )

    if duplicate_records.any():
        raise ValueError(
            "Duplicate house-device-month records were generated."
        )

    expected_records = (
        len(source_df) * len(months)
    )

    if len(historical_df) != expected_records:
        raise ValueError(
            "Unexpected number of generated records. "
            f"Expected: {expected_records}, "
            f"Actual: {len(historical_df)}"
        )

    # Every source household-device pair must exist in every month.
    expected_pairs = set(
        zip(source_df["house_id"], source_df["device"])
    )

    actual_pairs = set(
        zip(
            historical_df["house_id"],
            historical_df["device"]
        )
    )

    if actual_pairs != expected_pairs:
        raise ValueError(
            "Generated household-device pairs do not match source data."
        )

    expected_device_count = len(APPROVED_DEVICES)

    devices_per_house_month = (
        historical_df
        .groupby(["date", "house_id"])["device"]
        .nunique()
    )

    if not (
        devices_per_house_month == expected_device_count
    ).all():
        raise ValueError(
            "Some households have incomplete device records "
            "in one or more months."
        )

    if not historical_df["hours_day"].between(0, 24).all():
        raise ValueError(
            "Generated daily operating hours are outside the valid range."
        )

    if (historical_df["kwh_month"] < 0).any():
        raise ValueError(
            "Generated monthly consumption cannot be negative."
        )

    if not (
        historical_df["data_source"] == "synthetic"
    ).all():
        raise ValueError(
            "Generated records must be marked as synthetic."
        )

    # Check that power values remain consistent.
    expected_watt = historical_df["device"].map(
        APPROVED_DEVICES
    )

    if not (
        historical_df["watt"] == expected_watt
    ).all():
        raise ValueError(
            "Generated device power values are inconsistent."
        )

    # Verify monthly consumption formula using actual calendar days.
    dates = pd.to_datetime(historical_df["date"])

    expected_kwh = (
        historical_df["watt"]
        * historical_df["hours_day"]
        * dates.dt.days_in_month
        / 1000
    )

    difference = (
        historical_df["kwh_month"] - expected_kwh
    ).abs()

    if (difference > 0.001).any():
        raise ValueError(
            "Monthly consumption does not match the watt-hours formula."
        )

    return True


# ==========================================
# 6. Main Generation Function
# ==========================================

def generate_historical_data():

    print("\n===== HISTORICAL DATA GENERATION =====")

    # Project paths.
    project_dir = Path(__file__).resolve().parent.parent

    input_file = (
        project_dir
        / "data"
        / "egypt_household_data.csv"
    )

    output_file = (
        project_dir
        / "data"
        / "synthetic_monthly_history.csv"
    )

    # Load and validate original dataset.
    print("\n===== SOURCE DATA VALIDATION =====")

    df = load_and_validate_source_data(input_file)

    print(f"Valid Source Records: {len(df):,}")

    print(
        f"Number of Households: {df['house_id'].nunique():,}"
    )

    print(
        f"Number of Devices: {df['device'].nunique():,}"
    )

    # Generate 12 consecutive months.
    months = pd.date_range(
        start=START_DATE,
        end=END_DATE,
        freq="MS"
    )

    if len(months) != EXPECTED_MONTHS:
        raise ValueError(
            "The configured historical period must contain 12 months."
        )

    # Generate monthly records.
    print("\n===== GENERATING MONTHLY RECORDS =====")

    historical_df = generate_monthly_records(
        df,
        months
    )

    # Sort generated records.
    historical_df = historical_df.sort_values(
        by=["date", "house_id", "device"]
    ).reset_index(drop=True)

    # Validate generated dataset.
    print("\n===== GENERATED DATA VALIDATION =====")

    validate_historical_data(
        historical_df,
        df,
        months
    )

    print("Generated historical data passed all validation checks.")

    # Save dataset.
    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    historical_df.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    # Display summary.
    print("\n===== HISTORICAL DATA SUMMARY =====")

    print(
        f"Total Records: {len(historical_df):,}"
    )

    print(
        f"Number of Houses: {historical_df['house_id'].nunique():,}"
    )

    print(
        f"Number of Devices: {historical_df['device'].nunique():,}"
    )

    print(
        f"Number of Months: {historical_df['date'].nunique():,}"
    )

    print("\nHistorical Period:")

    print(
        historical_df["date"].min().strftime("%Y-%m"),
        "to",
        historical_df["date"].max().strftime("%Y-%m")
    )

    print("\nDataset Preview:")

    print(historical_df.head())

    print("\nMonthly Consumption:")

    monthly_consumption = (
        historical_df
        .groupby(["year", "month"])["kwh_month"]
        .sum()
        .round(2)
    )

    print(monthly_consumption)

    print("\nSaved To:")
    print(output_file)

    print("\nHISTORICAL DATA GENERATION COMPLETED SUCCESSFULLY!")

    return historical_df


if __name__ == "__main__":
    generate_historical_data()
