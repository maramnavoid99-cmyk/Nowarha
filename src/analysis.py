
import numpy as np
import pandas as pd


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

HOUSEHOLD_LEVELS = ["Low", "Medium", "High"]


# ==========================================
# MAIN HOUSEHOLD ANALYSIS FUNCTION
# ==========================================

def analyze_households(df):

    print("\n===== HOUSEHOLD CONSUMPTION ANALYSIS =====")

    # ==========================================
    # 1. INPUT VALIDATION
    # ==========================================

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError("Cannot analyze an empty dataset.")

    df = df.copy()

    # Validate device names
    df["device"] = (
        df["device"]
        .astype("string")
        .str.strip()
    )

    if df["device"].isna().any() or (df["device"] == "").any():
        raise ValueError(
            "Dataset contains missing or empty device names."
        )

    # Convert numeric columns
    numeric_columns = [
        "house_id",
        "watt",
        "hours_day",
        "kwh_month"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # Check missing and invalid numeric values
    if df[numeric_columns].isna().any().any():
        raise ValueError(
            "Dataset contains missing or invalid numeric values. "
            "Run data cleaning before analysis."
        )

    # Check infinite values
    if not np.isfinite(
        df[numeric_columns].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Dataset contains infinite numeric values."
        )

    # Validate household IDs
    if (
        (df["house_id"] <= 0).any()
        or (df["house_id"] % 1 != 0).any()
    ):
        raise ValueError(
            "Household IDs must be positive whole numbers."
        )

    # Validate device power
    if (df["watt"] <= 0).any():
        raise ValueError(
            "Device power values must be greater than zero."
        )

    # Validate operating hours
    if (
        (df["hours_day"] < 0).any()
        or (df["hours_day"] > 24).any()
    ):
        raise ValueError(
            "Daily operating hours must be between 0 and 24."
        )

    # Validate monthly consumption
    if (df["kwh_month"] < 0).any():
        raise ValueError(
            "Monthly energy consumption cannot be negative."
        )

    # Prevent duplicate household-device records
    duplicate_mask = df.duplicated(
        subset=["house_id", "device"],
        keep=False
    )

    if duplicate_mask.any():
        raise ValueError(
            "Duplicate household-device records found. "
            "Run data cleaning before analysis."
        )

    # ==========================================
    # 2. TOTAL MONTHLY CONSUMPTION PER HOUSE
    # ==========================================

    house_consumption = (
        df.groupby("house_id")["kwh_month"]
        .sum()
    )

    highest_house = house_consumption.idxmax()
    lowest_house = house_consumption.idxmin()

    highest_consumption = house_consumption.max()
    lowest_consumption = house_consumption.min()

    average_consumption = house_consumption.mean()

    print("\nHighest Consuming House:")
    print(highest_house, round(highest_consumption, 2))

    print("\nLowest Consuming House:")
    print(lowest_house, round(lowest_consumption, 2))

    print("\nAverage Household Consumption:")
    print(round(average_consumption, 2))

    # ==========================================
    # 3. HOUSEHOLD STATISTICS
    # ==========================================

    house_statistics = house_consumption.describe()

    top_10_houses = house_consumption.nlargest(10)

    # ==========================================
    # 4. DEVICE CONSUMPTION ANALYSIS
    # ==========================================

    device_consumption = (
        df.groupby("device")["kwh_month"]
        .sum()
        .sort_values(ascending=False)
    )

    # Mean consumption per available household-device record
    device_average = (
        df.groupby("device")["kwh_month"]
        .mean()
        .sort_values(ascending=False)
    )

    total_consumption = device_consumption.sum()

    if total_consumption > 0:
        device_percentage = (
            device_consumption / total_consumption * 100
        )
    else:
        device_percentage = device_consumption * 0

    # ==========================================
    # 5. HIGHEST CONSUMING HOUSE DETAILS
    # ==========================================

    highest_house_data = df[
        df["house_id"] == highest_house
    ].copy()

    highest_house_data = highest_house_data.sort_values(
        by="kwh_month",
        ascending=False
    )

    highest_house_total = (
        highest_house_data["kwh_month"].sum()
    )

    if highest_house_total > 0:
        highest_house_data["consumption_percentage"] = (
            highest_house_data["kwh_month"]
            / highest_house_total * 100
        )
    else:
        highest_house_data["consumption_percentage"] = 0.0

    # ==========================================
    # 6. ABNORMAL HOUSEHOLD DETECTION USING IQR
    # ==========================================

    q1 = house_consumption.quantile(0.25)
    q3 = house_consumption.quantile(0.75)

    iqr = q3 - q1

    upper_bound = q3 + (1.5 * iqr)

    abnormal_houses = house_consumption[
        house_consumption > upper_bound
    ].sort_values(ascending=False)

    # IQR identifies statistical outliers only.
    # It does not prove a technical fault or incorrect data.

    # ==========================================
    # 7. ABNORMAL HOUSE DEVICE COMPARISON
    # ==========================================

    overall_device_average = (
        df.groupby("device")["kwh_month"]
        .mean()
    )

    abnormal_comparison = []

    for house_id in abnormal_houses.index:

        house_data = df[
            df["house_id"] == house_id
        ].copy()

        house_data["overall_average"] = (
            house_data["device"].map(overall_device_average)
        )

        house_data["difference_from_average"] = (
            house_data["kwh_month"]
            - house_data["overall_average"]
        )

        abnormal_comparison.append(house_data)

    if abnormal_comparison:

        abnormal_comparison_df = pd.concat(
            abnormal_comparison,
            ignore_index=True
        )

    else:

        abnormal_comparison_df = pd.DataFrame(
            columns=[
                *df.columns,
                "overall_average",
                "difference_from_average"
            ]
        )

    if not abnormal_comparison_df.empty:

        # Store the household ID only when its device
        # consumption is above the overall device average.
        abnormal_comparison_df["above_average_house_id"] = (
            abnormal_comparison_df["house_id"].where(
                abnormal_comparison_df[
                    "difference_from_average"
                ] > 0
            )
        )

        device_anomaly_summary = (
            abnormal_comparison_df
            .groupby("device")
            .agg(
                houses_above_average=(
                    "above_average_house_id",
                    "nunique"
                ),
                average_difference=(
                    "difference_from_average",
                    "mean"
                )
            )
            .sort_values(
                by="houses_above_average",
                ascending=False
            )
        )

    else:

        device_anomaly_summary = pd.DataFrame(
            columns=[
                "houses_above_average",
                "average_difference"
            ]
        )

    # ==========================================
    # 8. DAILY CONSUMPTION
    # ==========================================

    df["kwh_day"] = (
        df["watt"] * df["hours_day"] / 1000
    )

    daily_device_consumption = (
        df.groupby("device")["kwh_day"]
        .mean()
        .sort_values(ascending=False)
    )

    daily_house_consumption = (
        df.groupby("house_id")["kwh_day"]
        .sum()
        .sort_values(ascending=False)
    )

    average_daily_house_consumption = (
        daily_house_consumption.mean()
    )

    # ==========================================
    # 9. HOUSEHOLD CLASSIFICATION
    # ==========================================

    house_classification = pd.DataFrame({
        "total_consumption": house_consumption
    })

    number_of_houses = len(house_consumption)

    if number_of_houses >= 3:

        # Use consumption quantiles as classification thresholds.
        # Equal consumption values always receive the same level.

        first_threshold = house_consumption.quantile(1 / 3)
        second_threshold = house_consumption.quantile(2 / 3)

        levels = pd.Series(
            "Low",
            index=house_consumption.index,
            dtype="object"
        )

        levels.loc[
            house_consumption > first_threshold
        ] = "Medium"

        levels.loc[
            house_consumption > second_threshold
        ] = "High"

        house_classification["consumption_level"] = (
            pd.Categorical(
                levels,
                categories=HOUSEHOLD_LEVELS,
                ordered=True
            )
        )

    else:

        # Not enough households for meaningful three-level grouping.
        house_classification["consumption_level"] = (
            pd.Categorical(
                ["Medium"] * number_of_houses,
                categories=HOUSEHOLD_LEVELS,
                ordered=True
            )
        )

    high_consumption_houses = house_classification[
        house_classification["consumption_level"] == "High"
    ].sort_values(
        by="total_consumption",
        ascending=False
    )

    high_house_ids = high_consumption_houses.index

    high_houses_data = df[
        df["house_id"].isin(high_house_ids)
    ].copy()

    # ==========================================
    # 10. DEVICE ANALYSIS IN HIGH CONSUMPTION HOUSES
    # ==========================================

    high_device_analysis = (
        high_houses_data.groupby("device")["kwh_month"]
        .agg(["mean", "sum"])
        .rename(columns={
            "mean": "average_kwh_month",
            "sum": "total_kwh_month"
        })
    )

    high_device_analysis["overall_average"] = (
        overall_device_average
    )

    high_device_analysis["difference"] = (
        high_device_analysis["average_kwh_month"]
        - high_device_analysis["overall_average"]
    )

    total_high_consumption = (
        high_houses_data["kwh_month"].sum()
    )

    if total_high_consumption > 0:

        high_device_analysis["contribution_percentage"] = (
            high_device_analysis["total_kwh_month"]
            / total_high_consumption * 100
        )

    else:

        high_device_analysis["contribution_percentage"] = 0.0

    high_device_analysis = high_device_analysis.sort_values(
        by="average_kwh_month",
        ascending=False
    )

    # ==========================================
    # 11. DEVICE OPERATING HOURS COMPARISON
    # ==========================================

    high_usage_hours = (
        high_houses_data.groupby("device")["hours_day"]
        .mean()
    )

    overall_usage_hours = (
        df.groupby("device")["hours_day"]
        .mean()
    )

    usage_comparison = pd.DataFrame({
        "high_houses_avg_hours": high_usage_hours,
        "overall_avg_hours": overall_usage_hours
    })

    usage_comparison["hours_difference"] = (
        usage_comparison["high_houses_avg_hours"]
        - usage_comparison["overall_avg_hours"]
    )

    usage_comparison = usage_comparison.sort_values(
        by="hours_difference",
        ascending=False
    )

    # ==========================================
    # 12. DISPLAY RESULTS
    # ==========================================

    print("\nTop 10 Houses:")
    print(top_10_houses.round(2))

    print("\nAbnormal Houses (IQR Statistical Outliers):")
    print(abnormal_houses.round(2))

    print("\nHousehold Classification:")
    print(
        house_classification["consumption_level"]
        .value_counts()
        .reindex(HOUSEHOLD_LEVELS, fill_value=0)
    )

    print("\nAverage Daily Household Consumption:")
    print(round(average_daily_house_consumption, 2))

    print("\nHigh Consumption Device Analysis:")
    print(high_device_analysis.round(2))

    print("\nDevice Usage Hours Comparison:")
    print(usage_comparison.round(2))

    # ==========================================
    # 13. RETURN ANALYSIS RESULTS
    # ==========================================

    return {
        "house_consumption": house_consumption,
        "house_statistics": house_statistics,
        "highest_house": highest_house,
        "lowest_house": lowest_house,
        "highest_house_data": highest_house_data,
        "device_consumption": device_consumption,
        "device_average": device_average,
        "device_percentage": device_percentage,
        "top_10_houses": top_10_houses,
        "abnormal_houses": abnormal_houses,
        "abnormal_comparison_df": abnormal_comparison_df,
        "device_anomaly_summary": device_anomaly_summary,
        "daily_device_consumption": daily_device_consumption,
        "daily_house_consumption": daily_house_consumption,
        "average_daily_house_consumption": average_daily_house_consumption,
        "house_classification": house_classification,
        "high_consumption_houses": high_consumption_houses,
        "high_houses_data": high_houses_data,
        "high_device_analysis": high_device_analysis,
        "usage_comparison": usage_comparison
    }
