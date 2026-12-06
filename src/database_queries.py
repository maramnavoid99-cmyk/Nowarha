
from pathlib import Path
import sqlite3

import pandas as pd

from src.database import get_connection, initialize_database


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

CURRENT_DATA_FILE = DATA_DIR / "egypt_household_data.csv"
HISTORICAL_DATA_FILE = DATA_DIR / "synthetic_monthly_history.csv"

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


# ============================================================
# DATA LOADING AND VALIDATION
# ============================================================

def read_csv_file(file_path):

    if not file_path.exists():
        raise FileNotFoundError(
            f"Required CSV file not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    if df.empty:
        raise ValueError(
            f"CSV file is empty: {file_path.name}"
        )

    if not df.columns.is_unique:
        raise ValueError(
            f"Duplicate column names in {file_path.name}"
        )

    return df


def validate_columns(df, required_columns, file_name):

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{file_name} is missing columns: {missing}"
        )


def validate_device_data(df):

    df = df.copy()

    df["device"] = (
        df["device"]
        .astype("string")
        .str.strip()
    )

    if df["device"].isnull().any():
        raise ValueError("Device names contain missing values.")

    unknown_devices = (
        set(df["device"]) - set(APPROVED_DEVICES)
    )

    if unknown_devices:
        raise ValueError(
            f"Unknown devices: {sorted(unknown_devices)}"
        )

    expected_watt = df["device"].map(APPROVED_DEVICES)

    if not (df["watt"] == expected_watt).all():
        raise ValueError(
            "Some device power values do not match approved values."
        )

    return df


def prepare_current_data():

    df = read_csv_file(CURRENT_DATA_FILE)

    required = [
        "house_id",
        "device",
        "watt",
        "hours_day",
        "kwh_month"
    ]

    validate_columns(
        df,
        required,
        CURRENT_DATA_FILE.name
    )

    df = df[required].copy()

    for column in [
        "house_id",
        "watt",
        "hours_day",
        "kwh_month"
    ]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    if df[required].isnull().any().any():
        raise ValueError(
            "Current dataset contains missing or invalid values."
        )

    df = validate_device_data(df)

    if (df["house_id"] <= 0).any():
        raise ValueError("House IDs must be positive.")

    if not df["hours_day"].between(0, 24).all():
        raise ValueError("Invalid daily operating hours.")

    if (df["kwh_month"] < 0).any():
        raise ValueError("Monthly consumption cannot be negative.")

    if df.duplicated(
        subset=["house_id", "device"]
    ).any():
        raise ValueError(
            "Duplicate household-device records found."
        )

    # The current dataset uses a 30-day monthly calculation.
    df["expected_kwh_month"] = (
        df["watt"] * df["hours_day"] * 30 / 1000
    ).round(3)

    df["difference"] = (
        df["kwh_month"] - df["expected_kwh_month"]
    ).abs().round(3)

    df["source_file"] = CURRENT_DATA_FILE.name

    return df


def prepare_historical_data():

    df = read_csv_file(HISTORICAL_DATA_FILE)

    required = [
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

    validate_columns(
        df,
        required,
        HISTORICAL_DATA_FILE.name
    )

    df = df[required].copy()

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    numeric_columns = [
        "year",
        "month",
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

    if df[required].isnull().any().any():
        raise ValueError(
            "Historical dataset contains missing or invalid values."
        )

    df = validate_device_data(df)

    if not df["hours_day"].between(0, 24).all():
        raise ValueError("Invalid historical operating hours.")

    if (df["kwh_month"] < 0).any():
        raise ValueError("Historical consumption cannot be negative.")

    if not (
        df["data_source"].astype(str).str.lower() == "synthetic"
    ).all():
        raise ValueError(
            "Historical records must be marked as synthetic."
        )

    # Convert the date into the month format used by SQLite.
    df["forecast_month"] = (
        df["date"].dt.strftime("%Y-%m")
    )

    if df.duplicated(
        subset=["house_id", "device", "forecast_month"]
    ).any():
        raise ValueError(
            "Duplicate household-device-month records found."
        )

    df["data_source"] = "Synthetic"

    return df


# ============================================================
# REFERENCE TABLES
# ============================================================

def load_devices(connection):

    records = [
        (name, watt)
        for name, watt in APPROVED_DEVICES.items()
    ]

    connection.executemany(
        """
        INSERT INTO devices (
            device_name,
            approved_watt
        )
        VALUES (?, ?)
        ON CONFLICT(device_name)
        DO UPDATE SET
            approved_watt = excluded.approved_watt
        """,
        records
    )


def load_households(connection, current_df, historical_df):

    house_ids = set(current_df["house_id"].astype(int))
    house_ids.update(
        historical_df["house_id"].astype(int)
    )

    records = [
        (int(house_id),)
        for house_id in sorted(house_ids)
    ]

    connection.executemany(
        """
        INSERT OR IGNORE INTO households (house_id)
        VALUES (?)
        """,
        records
    )


def get_device_ids(connection):

    rows = connection.execute(
        """
        SELECT device_id, device_name
        FROM devices
        """
    ).fetchall()

    return {
        row["device_name"]: row["device_id"]
        for row in rows
    }


# ============================================================
# LOAD CURRENT ENERGY RECORDS
# ============================================================

def load_current_records(connection, df, device_ids):

    records = []

    for row in df.itertuples(index=False):

        records.append((
            int(row.house_id),
            device_ids[row.device],
            float(row.watt),
            float(row.hours_day),
            float(row.kwh_month),
            float(row.expected_kwh_month),
            float(row.difference),
            row.source_file
        ))

    connection.executemany(
        """
        INSERT INTO energy_records (
            house_id,
            device_id,
            watt,
            hours_day,
            kwh_month,
            expected_kwh_month,
            difference,
            source_file
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)

        ON CONFLICT(house_id, device_id)
        DO UPDATE SET
            watt = excluded.watt,
            hours_day = excluded.hours_day,
            kwh_month = excluded.kwh_month,
            expected_kwh_month = excluded.expected_kwh_month,
            difference = excluded.difference,
            source_file = excluded.source_file
        """,
        records
    )

    return len(records)


# ============================================================
# LOAD HISTORICAL ENERGY RECORDS
# ============================================================

def load_historical_records(connection, df, device_ids):

    records = []

    for row in df.itertuples(index=False):

        records.append((
            int(row.house_id),
            device_ids[row.device],
            row.forecast_month,
            float(row.watt),
            float(row.hours_day),
            float(row.kwh_month),
            row.data_source
        ))

    connection.executemany(
        """
        INSERT INTO historical_energy_records (
            house_id,
            device_id,
            forecast_month,
            watt,
            hours_day,
            kwh_month,
            data_source
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)

        ON CONFLICT(house_id, device_id, forecast_month)
        DO UPDATE SET
            watt = excluded.watt,
            hours_day = excluded.hours_day,
            kwh_month = excluded.kwh_month,
            data_source = excluded.data_source
        """,
        records
    )

    return len(records)


# ============================================================
# MAIN DATABASE LOADING FUNCTION
# ============================================================

def load_all_data():

    print("\n===== NOWARHA DATABASE LOADING =====")

    # Prepare datasets.
    current_df = prepare_current_data()
    historical_df = prepare_historical_data()

    print(
        f"Current records prepared: {len(current_df):,}"
    )

    print(
        f"Historical records prepared: {len(historical_df):,}"
    )

    connection = get_connection()

    try:

        # Load everything in one transaction.
        load_devices(connection)

        load_households(
            connection,
            current_df,
            historical_df
        )

        device_ids = get_device_ids(connection)

        current_count = load_current_records(
            connection,
            current_df,
            device_ids
        )

        historical_count = load_historical_records(
            connection,
            historical_df,
            device_ids
        )

        connection.commit()

        print("\n===== LOADING COMPLETED =====")

        print(f"Devices: {len(device_ids):,}")

        print(
            f"Households: {connection.execute('SELECT COUNT(*) FROM households').fetchone()[0]:,}"
        )

        print(
            f"Current records processed: {current_count:,}"
        )

        print(
            f"Historical records processed: {historical_count:,}"
        )

    except Exception:

        connection.rollback()
        raise

    finally:

        connection.close()


# ============================================================
# READ DATA USING PANDAS AND SQL
# ============================================================

def read_sql_query(query, params=None):

    connection = get_connection()

    try:

        return pd.read_sql_query(
            query,
            connection,
            params=params
        )

    finally:

        connection.close()


def get_household_consumption(house_id):

    query = """
        SELECT
            h.house_id,
            d.device_name,
            e.watt,
            e.hours_day,
            e.kwh_month,
            e.expected_kwh_month,
            e.difference
        FROM energy_records e
        JOIN households h
            ON e.house_id = h.house_id
        JOIN devices d
            ON e.device_id = d.device_id
        WHERE h.house_id = ?
        ORDER BY e.kwh_month DESC
    """

    return read_sql_query(
        query,
        params=(house_id,)
    )


def get_device_consumption():

    query = """
        SELECT
            d.device_name,
            COUNT(e.record_id) AS record_count,
            ROUND(AVG(e.kwh_month), 2) AS average_kwh,
            ROUND(SUM(e.kwh_month), 2) AS total_kwh
        FROM devices d
        LEFT JOIN energy_records e
            ON d.device_id = e.device_id
        GROUP BY d.device_id, d.device_name
        ORDER BY total_kwh DESC
    """

    return read_sql_query(query)


def get_monthly_historical_consumption():

    query = """
        SELECT
            forecast_month,
            ROUND(SUM(kwh_month), 2) AS total_kwh
        FROM historical_energy_records
        GROUP BY forecast_month
        ORDER BY forecast_month
    """

    return read_sql_query(query)


def get_database_summary():

    query = """
        SELECT
            (SELECT COUNT(*) FROM households)
                AS households,

            (SELECT COUNT(*) FROM devices)
                AS devices,

            (SELECT COUNT(*) FROM energy_records)
                AS current_records,

            (SELECT COUNT(*) FROM historical_energy_records)
                AS historical_records
    """

    return read_sql_query(query)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    initialize_database()

    load_all_data()

    print("\n===== DATABASE SUMMARY =====")

    print(get_database_summary().to_string(index=False))

    print("\n===== DEVICE CONSUMPTION =====")

    print(
        get_device_consumption().to_string(index=False)
    )

    print("\n===== HISTORICAL MONTHLY CONSUMPTION =====")

    print(
        get_monthly_historical_consumption().to_string(index=False)
    )

    print("\nDATABASE QUERIES TEST COMPLETED SUCCESSFULLY!")
