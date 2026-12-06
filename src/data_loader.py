
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

MAIN_REQUIRED_COLUMNS = [
    "house_id",
    "device",
    "watt",
    "hours_day",
    "kwh_month",
]


def read_csv_file(file_path):
    """Read a CSV file and provide clear errors if reading fails."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"Required CSV file not found: {file_path}"
        )

    try:
        df = pd.read_csv(file_path, encoding="utf-8-sig")

    except pd.errors.EmptyDataError as error:
        raise ValueError(
            f"The CSV file is empty: {file_path.name}"
        ) from error

    except pd.errors.ParserError as error:
        raise ValueError(
            f"Invalid CSV structure in: {file_path.name}"
        ) from error

    except UnicodeDecodeError as error:
        raise ValueError(
            f"Encoding problem while reading: {file_path.name}"
        ) from error

    except OSError as error:
        raise OSError(
            f"Could not access the file: {file_path}"
        ) from error

    if df.empty:
        raise ValueError(
            f"The CSV file contains no data rows: {file_path.name}"
        )

    if df.columns.duplicated().any():
        raise ValueError(
            f"Duplicate column names found in: {file_path.name}"
        )

    return df


def load_data():
    """Load the main household dataset and device summary."""

    main_data_path = DATA_DIR / "egypt_household_data.csv"
    summary_data_path = DATA_DIR / "devices_summary.csv"

    # Load both datasets
    df = read_csv_file(main_data_path)
    summary = read_csv_file(summary_data_path)

    # Validate the main dataset structure
    missing_columns = [
        column
        for column in MAIN_REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Main dataset is missing required columns: "
            f"{missing_columns}"
        )

    print("Datasets loaded successfully!")
    print(f"Main dataset shape: {df.shape}")
    print(f"Device summary shape: {summary.shape}")

    return df, summary

