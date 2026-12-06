
import numpy as np
import pandas as pd


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

HIGH_PRIORITY_THRESHOLD = 20.0
MEDIUM_PRIORITY_THRESHOLD = 5.0
EXTRA_USAGE_HOURS_THRESHOLD = 0.5

REDUCED_HOURS_PER_DAY = 1.0
DAYS_PER_MONTH = 30


REQUIRED_ANALYSIS_RESULTS = [
    "high_device_analysis",
    "usage_comparison"
]

REQUIRED_DEVICE_COLUMNS = [
    "contribution_percentage",
    "difference"
]

REQUIRED_USAGE_COLUMNS = [
    "hours_difference"
]

RECOMMENDATION_COLUMNS = [
    "device",
    "contribution_percentage",
    "hours_difference",
    "consumption_difference",
    "priority",
    "recommendation",
    "priority_order"
]


# ==========================================
# DEVICE-SPECIFIC RECOMMENDATIONS
# ==========================================

DEVICE_RECOMMENDATIONS = {
    "تكييف": (
        "Reduce unnecessary AC operating hours, "
        "set a moderate temperature, and maintain "
        "regular filter cleaning."
    ),

    "سخان مياه": (
        "Schedule water heater operation only when "
        "hot water is needed and avoid unnecessary heating."
    ),

    "ثلاجة": (
        "Check door seals, avoid frequent door opening, "
        "and maintain an appropriate cooling temperature."
    ),

    "تلفزيون": (
        "Turn off the television when not in use, "
        "avoid leaving it on standby, and adjust "
        "screen brightness when appropriate."
    ),

    "غسالة": (
        "Run the washing machine with full loads when "
        "possible, use suitable washing programs, "
        "and avoid unnecessary cycles."
    ),

    "غلاية مياه": (
        "Heat only the amount of water needed and "
        "avoid repeatedly boiling unused water."
    ),

    "مروحة": (
        "Turn off fans in unoccupied rooms and use "
        "natural ventilation when conditions allow."
    ),

    "إضاءة": (
        "Turn off lights in unused rooms and consider "
        "energy-efficient LED lighting."
    ),

    "مكواة": (
        "Organize ironing tasks into fewer sessions "
        "and avoid keeping the iron switched on "
        "when it is not being used."
    ),

    "ميكروويف": (
        "Use suitable heating times and avoid "
        "unnecessary repeated heating."
    )
}


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def validate_numeric_values(df, columns, dataset_name):

    for column in columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    if df[columns].isna().any().any():

        invalid_columns = df[columns].columns[
            df[columns].isna().any()
        ].tolist()

        raise ValueError(
            f"{dataset_name} contains missing or "
            f"invalid numeric values in: {invalid_columns}"
        )

    if not np.isfinite(
        df[columns].to_numpy(dtype=float)
    ).all():

        raise ValueError(
            f"{dataset_name} contains infinite numeric values."
        )

    return df


# ==========================================
# 1. GENERATE SMART RECOMMENDATIONS
# ==========================================

def generate_recommendations(analysis_results):

    print("\n===== SMART ENERGY SAVING RECOMMENDATIONS =====")

    # Validate input
    if not isinstance(analysis_results, dict):

        raise TypeError(
            "Analysis results must be provided as a dictionary."
        )

    for key in REQUIRED_ANALYSIS_RESULTS:

        if key not in analysis_results:

            raise ValueError(
                f"Missing analysis result: {key}"
            )

    high_device_analysis = analysis_results[
        "high_device_analysis"
    ]

    usage_comparison = analysis_results[
        "usage_comparison"
    ]

    if not isinstance(high_device_analysis, pd.DataFrame):

        raise TypeError(
            "high_device_analysis must be a DataFrame."
        )

    if not isinstance(usage_comparison, pd.DataFrame):

        raise TypeError(
            "usage_comparison must be a DataFrame."
        )

    # Validate required columns
    for column in REQUIRED_DEVICE_COLUMNS:

        if column not in high_device_analysis.columns:

            raise ValueError(
                "Missing column in high_device_analysis: "
                f"{column}"
            )

    for column in REQUIRED_USAGE_COLUMNS:

        if column not in usage_comparison.columns:

            raise ValueError(
                "Missing column in usage_comparison: "
                f"{column}"
            )

    if high_device_analysis.index.has_duplicates:

        raise ValueError(
            "Duplicate device names found in high_device_analysis."
        )

    if usage_comparison.index.has_duplicates:

        raise ValueError(
            "Duplicate device names found in usage_comparison."
        )

    # Handle empty data
    if high_device_analysis.empty:

        print("\nNo device data available for recommendations.")

        return pd.DataFrame(
            columns=RECOMMENDATION_COLUMNS
        )

    # Validate numeric values without replacing missing data with zero
    device_data = high_device_analysis[
        REQUIRED_DEVICE_COLUMNS
    ].copy()

    usage_data = usage_comparison[
        REQUIRED_USAGE_COLUMNS
    ].copy()

    device_data = validate_numeric_values(
        device_data,
        REQUIRED_DEVICE_COLUMNS,
        "High device analysis"
    )

    usage_data = validate_numeric_values(
        usage_data,
        REQUIRED_USAGE_COLUMNS,
        "Usage comparison"
    )

    if (device_data["contribution_percentage"] < 0).any():

        raise ValueError(
            "Contribution percentages cannot be negative."
        )

    # Every analyzed device must have a corresponding usage comparison
    missing_devices = [
        device
        for device in device_data.index
        if device not in usage_data.index
    ]

    if missing_devices:

        raise ValueError(
            "Missing operating-hours comparison for devices: "
            f"{missing_devices}"
        )

    # ==========================================
    # PREPARE RECOMMENDATIONS
    # ==========================================

    recommendations = []

    for device in device_data.index:

        contribution = float(
            device_data.loc[
                device,
                "contribution_percentage"
            ]
        )

        difference = float(
            device_data.loc[
                device,
                "difference"
            ]
        )

        hours_diff = float(
            usage_data.loc[
                device,
                "hours_difference"
            ]
        )

        # Determine priority
        if contribution >= HIGH_PRIORITY_THRESHOLD:

            priority = "High"

        elif (
            contribution >= MEDIUM_PRIORITY_THRESHOLD
            or (
                hours_diff >= EXTRA_USAGE_HOURS_THRESHOLD
                and difference > 0
            )
        ):

            priority = "Medium"

        else:

            priority = "Low"

        # Select device-specific recommendation
        recommendation = DEVICE_RECOMMENDATIONS.get(
            device,
            (
                "Review this device's operating schedule, "
                "avoid unnecessary usage, and monitor "
                "its monthly energy consumption."
            )
        )

        # Add extra guidance when operating hours are high
        if (
            device not in DEVICE_RECOMMENDATIONS
            and hours_diff >= EXTRA_USAGE_HOURS_THRESHOLD
            and difference > 0
        ):

            recommendation = (
                "Review daily operating hours and reduce "
                "unnecessary usage."
            )

        recommendations.append({
            "device": device,
            "contribution_percentage": contribution,
            "hours_difference": hours_diff,
            "consumption_difference": difference,
            "priority": priority,
            "recommendation": recommendation
        })

    # ==========================================
    # SORT RECOMMENDATIONS BY PRIORITY
    # ==========================================

    recommendations_df = pd.DataFrame(
        recommendations
    )

    priority_order = {
        "High": 1,
        "Medium": 2,
        "Low": 3
    }

    recommendations_df["priority_order"] = (
        recommendations_df["priority"].map(
            priority_order
        )
    )

    recommendations_df = recommendations_df.sort_values(
        by=[
            "priority_order",
            "contribution_percentage"
        ],
        ascending=[True, False]
    ).reset_index(drop=True)

    # ==========================================
    # DISPLAY RESULTS
    # ==========================================

    print("\nEnergy Saving Recommendations:")

    print(
        recommendations_df[
            [
                "device",
                "contribution_percentage",
                "hours_difference",
                "priority",
                "recommendation"
            ]
        ].round(2).to_string(index=False)
    )

    print("\nPriority Thresholds:")
    print(
        f"High: contribution >= {HIGH_PRIORITY_THRESHOLD}%"
    )
    print(
        f"Medium: contribution >= {MEDIUM_PRIORITY_THRESHOLD}% "
        f"or extra usage >= {EXTRA_USAGE_HOURS_THRESHOLD} hours"
    )

    # Return results
    return recommendations_df


# ==========================================
# 2. ESTIMATE ENERGY SAVINGS
# ==========================================

def estimate_energy_savings(high_houses_data):

    print("\n===== ESTIMATED ENERGY SAVINGS SCENARIO =====")

    # ==========================================
    # INPUT VALIDATION
    # ==========================================

    if not isinstance(high_houses_data, pd.DataFrame):

        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    required_columns = [
        "house_id",
        "device",
        "watt",
        "hours_day",
        "kwh_month"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in high_houses_data.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if high_houses_data.empty:

        raise ValueError(
            "Cannot estimate savings from an empty dataset."
        )

    df = high_houses_data.copy()

    # Normalize device names
    df["device"] = (
        df["device"]
        .astype("string")
        .str.strip()
    )

    if df["device"].isna().any() or (df["device"] == "").any():

        raise ValueError(
            "Dataset contains missing or empty device names."
        )

    numeric_columns = [
        "house_id",
        "watt",
        "hours_day",
        "kwh_month"
    ]

    df = validate_numeric_values(
        df,
        numeric_columns,
        "High household data"
    )

    # Validate household IDs
    if (
        (df["house_id"] <= 0).any()
        or (df["house_id"] % 1 != 0).any()
    ):

        raise ValueError(
            "Household IDs must be positive whole numbers."
        )

    # Prevent duplicate household-device records
    duplicate_mask = df.duplicated(
        subset=["house_id", "device"],
        keep=False
    )

    if duplicate_mask.any():

        raise ValueError(
            "Duplicate household-device records found."
        )

    # ==========================================
    # SELECT AC RECORDS
    # ==========================================

    ac_data = df[
        df["device"] == "تكييف"
    ].copy()

    total_high_houses = int(
        df["house_id"].nunique()
    )

    total_ac_records = len(ac_data)

    # Identify invalid AC records instead of silently dropping them
    invalid_ac_mask = (
        (ac_data["watt"] <= 0)
        | (ac_data["hours_day"] < 0)
        | (ac_data["hours_day"] > 24)
        | (ac_data["kwh_month"] < 0)
    )

    excluded_ac_records = int(
        invalid_ac_mask.sum()
    )

    valid_ac_data = ac_data.loc[
        ~invalid_ac_mask
    ].copy()

    # Other device records must have valid physical values
    non_ac_data = df[
        df["device"] != "تكييف"
    ]

    invalid_non_ac_mask = (
        (non_ac_data["watt"] <= 0)
        | (non_ac_data["hours_day"] < 0)
        | (non_ac_data["hours_day"] > 24)
        | (non_ac_data["kwh_month"] < 0)
    )

    if invalid_non_ac_mask.any():

        raise ValueError(
            "Invalid numeric values found in non-AC records."
        )

    # ==========================================
    # CALCULATE ESTIMATED SAVINGS
    # ==========================================

    actual_reduced_hours = valid_ac_data[
        "hours_day"
    ].clip(
        upper=REDUCED_HOURS_PER_DAY
    )

    calculated_savings = (
        valid_ac_data["watt"]
        * actual_reduced_hours
        * DAYS_PER_MONTH
        / 1000
    )

    # Savings cannot exceed actual monthly consumption
    valid_ac_data["estimated_saving_kwh"] = (
        calculated_savings.clip(
            upper=valid_ac_data["kwh_month"]
        )
    )

    total_estimated_saving = float(
        valid_ac_data["estimated_saving_kwh"].sum()
    )

    total_high_houses_consumption = float(
        df["kwh_month"].sum()
    )

    # ==========================================
    # CALCULATE SAVING PERCENTAGE
    # ==========================================

    if total_high_houses_consumption > 0:

        saving_percentage = (
            total_estimated_saving
            / total_high_houses_consumption
            * 100
        )

    else:

        saving_percentage = 0.0

    number_of_houses = int(
        valid_ac_data["house_id"].nunique()
    )

    valid_ac_records = len(valid_ac_data)

    # ==========================================
    # DISPLAY RESULTS
    # ==========================================

    print("\nTotal High Consumption Houses:")
    print(total_high_houses)

    print("\nHigh Consumption Houses with Valid AC Records:")
    print(number_of_houses)

    print("\nTotal AC Records:")
    print(total_ac_records)

    print("\nExcluded Invalid AC Records:")
    print(excluded_ac_records)

    print("\nValid AC Records Used:")
    print(valid_ac_records)

    print("\nAssumed Daily AC Reduction:")
    print(REDUCED_HOURS_PER_DAY, "hour per day")

    print("\nEstimated Monthly Energy Savings:")
    print(round(total_estimated_saving, 2), "kWh")

    print("\nEstimated Saving Percentage:")
    print(round(saving_percentage, 2), "%")

    print(
        "\nNote: These figures represent an estimated scenario "
        "based on the available data and assumptions, "
        "not guaranteed actual savings."
    )

    # ==========================================
    # RETURN RESULTS
    # ==========================================

    return {
        "estimated_saving_kwh": total_estimated_saving,
        "saving_percentage": saving_percentage,
        "number_of_houses": number_of_houses,
        "total_high_houses": total_high_houses,
        "total_ac_records": total_ac_records,
        "valid_ac_records": valid_ac_records,
        "excluded_ac_records": excluded_ac_records
    }
