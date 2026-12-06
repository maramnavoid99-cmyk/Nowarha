
from pathlib import Path
import sqlite3


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATABASE_PATH = DATA_DIR / "nowarha.db"


# ============================================================
# DATABASE CONNECTION
# ============================================================

def get_connection():

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(
        DATABASE_PATH,
        timeout=30
    )

    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")

    return connection


# ============================================================
# DATABASE SCHEMA
# ============================================================

SCHEMA = """

CREATE TABLE IF NOT EXISTS devices (
    device_id INTEGER PRIMARY KEY AUTOINCREMENT,
    device_name TEXT NOT NULL UNIQUE,
    approved_watt REAL NOT NULL CHECK (approved_watt > 0)
);

CREATE TABLE IF NOT EXISTS households (
    house_id INTEGER PRIMARY KEY CHECK (house_id > 0),
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS energy_records (
    record_id INTEGER PRIMARY KEY AUTOINCREMENT,
    house_id INTEGER NOT NULL,
    device_id INTEGER NOT NULL,
    watt REAL NOT NULL CHECK (watt > 0),
    hours_day REAL NOT NULL CHECK (hours_day BETWEEN 0 AND 24),
    kwh_month REAL NOT NULL CHECK (kwh_month >= 0),
    expected_kwh_month REAL,
    difference REAL,
    source_file TEXT,
    loaded_at TEXT DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (house_id) REFERENCES households(house_id),
    FOREIGN KEY (device_id) REFERENCES devices(device_id),
    UNIQUE (house_id, device_id)
);

CREATE TABLE IF NOT EXISTS historical_energy_records (
    historical_id INTEGER PRIMARY KEY AUTOINCREMENT,
    house_id INTEGER NOT NULL,
    device_id INTEGER NOT NULL,
    forecast_month TEXT NOT NULL,
    watt REAL NOT NULL CHECK (watt > 0),
    hours_day REAL NOT NULL CHECK (hours_day BETWEEN 0 AND 24),
    kwh_month REAL NOT NULL CHECK (kwh_month >= 0),
    data_source TEXT NOT NULL DEFAULT 'Synthetic',
    loaded_at TEXT DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (house_id) REFERENCES households(house_id),
    FOREIGN KEY (device_id) REFERENCES devices(device_id),
    UNIQUE (house_id, device_id, forecast_month)
);

CREATE TABLE IF NOT EXISTS forecast_runs (
    forecast_run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    forecast_month TEXT NOT NULL,
    selected_model TEXT NOT NULL,
    data_source TEXT NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS forecast_details (
    forecast_detail_id INTEGER PRIMARY KEY AUTOINCREMENT,
    forecast_run_id INTEGER NOT NULL,
    forecast_level TEXT NOT NULL
        CHECK (forecast_level IN ('overall', 'household', 'device')),
    house_id INTEGER,
    device_id INTEGER,
    predicted_kwh REAL NOT NULL CHECK (predicted_kwh >= 0),
    FOREIGN KEY (forecast_run_id) REFERENCES forecast_runs(forecast_run_id),
    FOREIGN KEY (house_id) REFERENCES households(house_id),
    FOREIGN KEY (device_id) REFERENCES devices(device_id),
    CHECK (
        (forecast_level = 'overall' AND house_id IS NULL AND device_id IS NULL)
        OR
        (forecast_level = 'household' AND house_id IS NOT NULL AND device_id IS NULL)
        OR
        (forecast_level = 'device' AND house_id IS NULL AND device_id IS NOT NULL)
    )
);

CREATE INDEX IF NOT EXISTS idx_energy_house
ON energy_records(house_id);

CREATE INDEX IF NOT EXISTS idx_energy_device
ON energy_records(device_id);

CREATE INDEX IF NOT EXISTS idx_historical_month
ON historical_energy_records(forecast_month);

CREATE INDEX IF NOT EXISTS idx_historical_house
ON historical_energy_records(house_id);

CREATE INDEX IF NOT EXISTS idx_forecast_month
ON forecast_runs(forecast_month);

CREATE INDEX IF NOT EXISTS idx_forecast_run
ON forecast_details(forecast_run_id);

"""


# ============================================================
# CREATE TABLES
# ============================================================

def create_tables():

    connection = get_connection()

    try:
        connection.executescript(SCHEMA)
        connection.commit()

        print("Database tables created successfully!")

    except sqlite3.Error:
        connection.rollback()
        raise

    finally:
        connection.close()


# ============================================================
# DATABASE INITIALIZATION
# ============================================================

def initialize_database():

    create_tables()

    print("\n===== DATABASE INITIALIZED =====")
    print(f"Database location: {DATABASE_PATH}")


# ============================================================
# DATABASE VERIFICATION
# ============================================================

def verify_database():

    connection = get_connection()

    try:
        tables = connection.execute(
            "SELECT name FROM sqlite_master"
        ).fetchall()

        print("\n===== DATABASE TABLES =====")

        for table in tables:
            if not table["name"].startswith("sqlite_"):
                print("-", table["name"])

        integrity = connection.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0]

        print("\nDatabase Integrity:", integrity)

    finally:
        connection.close()


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    initialize_database()
    verify_database()

