
import pandas as pd


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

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

REQUIRED_COLUMNS = [
    "house_id",
    "device",
    "watt",
    "hours_day",
    "kwh_month"
]

ENERGY_TOLERANCE = 0.01


# ==========================================
# MAIN DATA CLEANING FUNCTION
# ==========================================

def inspect_data(df):

    print("\n===== INITIAL DATA EXPLORATION =====")

    # Validate input
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    # Work on a copy to preserve original data
    df = df.copy()

    # ==========================================
    # 1. REQUIRED COLUMNS VALIDATION
    # ==========================================

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    original_rows = len(df)

    print("\nOriginal Dataset Shape:")
    print(df.shape)

    print("\nOriginal Dataset Preview:")
    print(df.head())

    # ==========================================
    # 2. DATA TYPE VALIDATION
    # ==========================================

    print("\n===== DATA TYPE VALIDATION =====")

    numeric_columns = [
        "house_id",
        "watt",
        "hours_day",
        "kwh_month"
    ]

    for column in numeric_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df["device"] = (
        df["device"]
        .astype("string")
        .str.strip()
    )

    df["device"] = df["device"].replace("", pd.NA)

    print("\nUpdated Data Types:")
    print(df.dtypes)

    # ==========================================
    # 3. MISSING VALUES HANDLING
    # ==========================================

    print("\n===== MISSING VALUES =====")

    missing_mask = df[REQUIRED_COLUMNS].isna().any(axis=1)

    missing_count = int(missing_mask.sum())

    print("Missing Records Found:", missing_count)

    df = df.loc[~missing_mask].copy()

    print("Missing Records Removed:", missing_count)

    # ==========================================
    # 4. EXACT DUPLICATES
    # ==========================================

    print("\n===== EXACT DUPLICATES =====")

    exact_duplicate_count = int(df.duplicated().sum())

    print("Exact Duplicate Rows Found:", exact_duplicate_count)

    df = df.drop_duplicates().copy()

    print("Exact Duplicate Rows Removed:", exact_duplicate_count)

    # ==========================================
    # 5. INVALID NUMERIC VALUES
    # ==========================================

    print("\n===== INVALID NUMERIC VALUES =====")

    invalid_numeric_mask = (
        (df["house_id"] <= 0) |
        (df["house_id"] % 1 != 0) |
        (df["watt"] <= 0) |
        (df["hours_day"] < 0) |
        (df["hours_day"] > 24) |
        (df["kwh_month"] < 0)
    )

    invalid_numeric_count = int(invalid_numeric_mask.sum())

    print("Invalid Numeric Records:", invalid_numeric_count)

    df = df.loc[~invalid_numeric_mask].copy()

    print("Invalid Numeric Records Removed:", invalid_numeric_count)

    # ==========================================
    # 6. DEVICE VALIDATION
    # ==========================================

    print("\n===== DEVICE VALIDATION =====")

    unknown_device_mask = ~df["device"].isin(
        APPROVED_DEVICES.keys()
    )

    unknown_device_count = int(unknown_device_mask.sum())

    print("Unknown Device Records:", unknown_device_count)

    df = df.loc[~unknown_device_mask].copy()

    print("Unknown Device Records Removed:", unknown_device_count)

    # Validate device power ratings
    expected_watt = df["device"].map(APPROVED_DEVICES)

    invalid_power_mask = df["watt"] != expected_watt

    invalid_power_count = int(invalid_power_mask.sum())

    print("\nIncorrect Device Power Records:", invalid_power_count)

    if invalid_power_count > 0:
        print(df.loc[invalid_power_mask])

    df = df.loc[~invalid_power_mask].copy()

    print("Incorrect Power Records Removed:", invalid_power_count)

    # ==========================================
    # 7. DUPLICATE DEVICES WITHIN HOUSEHOLDS
    # ==========================================

    print("\n===== HOUSEHOLD-DEVICE DUPLICATES =====")

    duplicate_device_mask = df.duplicated(
        subset=["house_id", "device"],
        keep=False
    )

    duplicate_device_count = int(duplicate_device_mask.sum())

    affected_households = int(
        df.loc[duplicate_device_mask, "house_id"].nunique()
    )

    print("Duplicate Device Records:", duplicate_device_count)
    print("Affected Households:", affected_households)

    if duplicate_device_count > 0:
        print("\nConflicting Records:")
        print(df.loc[duplicate_device_mask])

    # Remove all conflicting records for the same household-device pair
    df = df.loc[~duplicate_device_mask].copy()

    print("Conflicting Device Records Removed:", duplicate_device_count)

    # ==========================================
    # 8. HOUSEHOLD DEVICE COMPLETENESS
    # ==========================================

    print("\n===== HOUSEHOLD DEVICE COMPLETENESS =====")

    expected_devices = set(APPROVED_DEVICES.keys())

    if not df.empty:

        devices_per_house = (
            df.groupby("house_id")["device"]
            .agg(list)
        )

        incomplete_household_ids = [
            house_id
            for house_id, devices in devices_per_house.items()
            if set(devices) != expected_devices
        ]

        complete_count = (
            len(devices_per_house) - len(incomplete_household_ids)
        )

        print("Total Households:", df["house_id"].nunique())
        print("Complete Households:", complete_count)
        print("Incomplete Households:", len(incomplete_household_ids))

        if incomplete_household_ids:

            print("\nMissing Devices Per Household:")

            for house_id in incomplete_household_ids:

                existing_devices = set(
                    devices_per_house.loc[house_id]
                )

                missing_devices = sorted(
                    expected_devices - existing_devices
                )

                print(f"House {house_id}: {missing_devices}")

    else:
        print("No valid records available for household validation.")

    # ==========================================
    # 9. DEVICE POWER CONSISTENCY
    # ==========================================

    print("\n===== DEVICE POWER CONSISTENCY =====")

    if not df.empty:

        device_power = (
            df.groupby("device")["watt"]
            .agg(["min", "max", "nunique"])
        )

        print(device_power)

    else:
        print("No valid records available for power analysis.")

    # ==========================================
    # 10. ENERGY CONSUMPTION VALIDATION
    # ==========================================

    print("\n===== ENERGY CONSUMPTION VALIDATION =====")

    df["expected_kwh_month"] = (
        df["watt"] * df["hours_day"] * 30 / 1000
    )

    df["difference"] = (
        df["kwh_month"] - df["expected_kwh_month"]
    ).abs()

    inconsistent_energy = df[
        df["difference"] > ENERGY_TOLERANCE
    ]

    print(
        "Inconsistent Energy Records:",
        len(inconsistent_energy)
    )

    if not inconsistent_energy.empty:

        print("\nInconsistent Records Preview:")
        print(inconsistent_energy.head())

    if not df.empty:

        print(
            "\nMaximum Consumption Difference:",
            round(df["difference"].max(), 4)
        )

        print(
            "Average Consumption Difference:",
            round(df["difference"].mean(), 4)
        )

    else:
        print("No valid records available for energy validation.")

    # ==========================================
    # 11. FINAL DATA VALIDATION
    # ==========================================

    print("\n===== FINAL DATA VALIDATION =====")

    removed_rows = original_rows - len(df)

    print("Original Rows:", original_rows)
    print("Final Rows:", len(df))
    print("Total Removed Rows:", removed_rows)

    print("\nFinal Dataset Shape:")
    print(df.shape)

    print("\nRemaining Missing Values:")
    print(df[REQUIRED_COLUMNS].isnull().sum())

    print("\nRemaining Exact Duplicate Rows:")
    print(df.duplicated().sum())

    print("\nRemaining Household-Device Duplicates:")
    print(
        df.duplicated(
            subset=["house_id", "device"]
        ).sum()
    )

    print("\nFinal Dataset Information:")
    df.info()
    
    print("\n===== DATA CLEANING COMPLETED =====")

    return df
