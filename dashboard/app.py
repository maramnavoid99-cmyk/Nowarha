from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go


# ============================================================
# 1. PROJECT ROOT
# ============================================================

def find_project_root(start: Path) -> Path:
    start = start.resolve()

    for candidate in [start, *start.parents]:
        if (candidate / "src").is_dir() and (candidate / "data").is_dir():
            return candidate

    raise FileNotFoundError(
        "Could not locate the Nowarha project root."
    )


ROOT = find_project_root(Path(__file__).resolve().parent)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ============================================================
# 2. PROJECT IMPORTS
# ============================================================

from src.data_loader import load_data
from src.data_cleaning import inspect_data
from src.analysis import analyze_households
from src.recommendations import (
    generate_recommendations,
    estimate_energy_savings,
)
from src.database import get_connection, DATABASE_PATH


# ============================================================
# 3. PAGE CONFIGURATION & PATHS
# ============================================================

st.set_page_config(
    page_title="نورها | ذكاء استهلاك الطاقة",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"

BASE_FILE = DATA_DIR / "egypt_household_data.csv"
SUMMARY_FILE = DATA_DIR / "devices_summary.csv"
HISTORY_FILE = DATA_DIR / "synthetic_monthly_history.csv"

FORECAST_FILE = REPORTS_DIR / "final_forecast_2026_12.csv"
DEVICE_FORECAST_FILE = REPORTS_DIR / "device_forecast_2026_12.csv"
HOUSE_FORECAST_FILE = REPORTS_DIR / "household_forecast_2026_12.csv"
MODEL_FILE = REPORTS_DIR / "forecast_model_comparison.csv"
SELECTED_MODEL_FILE = REPORTS_DIR / "selected_forecast_model.csv"
TEST_FILE = REPORTS_DIR / "forecast_test_results.csv"
DEVICE_ERRORS_FILE = REPORTS_DIR / "forecast_device_errors.csv"


# ============================================================
# 4. VISUAL THEME — BLACK & GOLD
# ============================================================

COLORS = {
    "background": "#050505",
    "surface": "#101010",
    "surface_light": "#1B1A17",
    "gold": "#C9A45C",
    "gold_light": "#F0D99B",
    "text": "#F5F2EA",
    "muted": "#A9A397",
    "blue": "#8D9EB5",
    "green": "#91B69B",
    "red": "#C98278",
    "orange": "#D7A66A",
}

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;500;600;700;800&family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        --bg:#050505;
        --surface:#101010;
        --surface2:#1B1A17;
        --gold:#C9A45C;
        --gold2:#F0D99B;
        --text:#F5F2EA;
        --muted:#A9A397;
        --line:rgba(201,164,92,.20);
    }

    html, body, [class*="css"] {
        font-family:'Cairo','Inter',sans-serif;
    }

    .stApp {
        color:var(--text);
        background:
          radial-gradient(ellipse at 85% 0%,rgba(201,164,92,.13),transparent 34%),
          radial-gradient(ellipse at 5% 45%,rgba(201,164,92,.055),transparent 34%),
          radial-gradient(ellipse at 70% 100%,rgba(201,164,92,.07),transparent 30%),
          linear-gradient(145deg,#030303 0%,#0B0B0A 48%,#050505 100%);
        background-attachment:fixed;
    }

    [data-testid="stHeader"] {
        background:rgba(5,5,5,.88);
    }

    [data-testid="stSidebar"] {
        background:
          radial-gradient(ellipse at 50% 0%,rgba(201,164,92,.10),transparent 45%),
          linear-gradient(180deg,#11100D,#080807 65%,#030303);
        border-right:1px solid var(--line);
    }

    [data-testid="stSidebar"] > div {
        padding-top:1.35rem;
    }

    [data-testid="stMainBlockContainer"], .block-container {
        max-width:1660px;
        padding-top:1.55rem;
        padding-bottom:2.8rem;
        padding-left:2.7rem;
        padding-right:2.7rem;
    }

    h1,h2,h3,h4,p,label {
        color:var(--text);
    }

    [data-testid="stMetric"] {
        background:
          linear-gradient(145deg,rgba(31,28,22,.96),rgba(13,13,12,.98));
        border:1px solid rgba(201,164,92,.22);
        border-radius:16px;
        padding:17px 19px;
        min-height:108px;
        box-shadow:0 8px 28px rgba(0,0,0,.20);
        transition:all .25s ease;
    }

    [data-testid="stMetric"]:hover {
        border-color:rgba(240,217,155,.55);
        transform:translateY(-2px);
        box-shadow:0 10px 30px rgba(201,164,92,.08);
    }

    [data-testid="stMetricLabel"] {
        color:var(--muted)!important;
        font-size:12px!important;
    }

    [data-testid="stMetricValue"] {
        color:var(--gold2)!important;
        font-weight:800!important;
        font-size:clamp(1.1rem,2vw,1.7rem)!important;
    }

    [data-testid="stMetricDelta"] {
        font-size:11px!important;
    }

    [data-testid="stPlotlyChart"] {
        background:rgba(15,14,12,.66);
        border:1px solid rgba(201,164,92,.17);
        border-radius:16px;
        padding:8px;
        box-shadow:0 8px 24px rgba(0,0,0,.16);
    }

    [data-testid="stDataFrame"] {
        border:1px solid rgba(201,164,92,.20);
        border-radius:13px;
        overflow:hidden;
    }

    [data-testid="stExpander"] {
        background:rgba(18,17,14,.65);
        border:1px solid rgba(201,164,92,.20);
        border-radius:13px;
    }

    div[data-baseweb="select"] > div {
        background:#171613;
        border:1px solid rgba(201,164,92,.25);
        border-radius:10px;
    }

    textarea, input {
        background:#12110F!important;
        color:var(--text)!important;
        border-color:rgba(201,164,92,.25)!important;
    }

    .stButton > button,
    .stDownloadButton > button {
        background:linear-gradient(120deg,#E6CD91,#B68D48);
        color:#100E09;
        border:1px solid rgba(240,217,155,.35);
        border-radius:10px;
        font-weight:800;
        min-height:41px;
        transition:all .2s ease;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        background:linear-gradient(120deg,#F4E3B5,#D1AB65);
        color:#080705;
        border:1px solid #F0D99B;
        box-shadow:0 4px 18px rgba(201,164,92,.16);
        transform:translateY(-1px);
    }

    .brand {
        direction:rtl;
        text-align:center;
        font-family:'Cairo',sans-serif;
        font-size:47px;
        font-weight:800;
        letter-spacing:-2px;
        padding:8px 0 0;
        background:linear-gradient(
            115deg,
            #FFF1C7 0%,
            #DCC080 25%,
            #B88C43 50%,
            #F1DDA5 72%,
            #C9A45C 100%
        );
        -webkit-background-clip:text;
        background-clip:text;
        -webkit-text-fill-color:transparent;
        filter:drop-shadow(0 0 13px rgba(201,164,92,.24));
        position:relative;
    }

    .brand-sub {
        text-align:center;
        color:#A99A78;
        font-family:Inter,sans-serif;
        font-size:9px;
        letter-spacing:2.2px;
        margin:0 0 18px;
    }

    .eyebrow {
        color:var(--gold);
        font-family:Inter,sans-serif;
        font-size:10px;
        font-weight:800;
        letter-spacing:1.8px;
        margin-bottom:7px;
    }

    .hero-title {
        color:#F3E8D0;
        font-size:29px;
        font-weight:800;
        line-height:1.55;
        margin-bottom:5px;
    }

    .hero-desc {
        color:#B9B2A5;
        font-size:14px;
        line-height:2;
        margin-bottom:22px;
    }

    .section-title {
        color:var(--gold2);
        font-size:18px;
        font-weight:800;
        margin:25px 0 3px;
    }

    .section-sub {
        color:#9B9588;
        font-family:Inter,sans-serif;
        font-size:9px;
        letter-spacing:1.25px;
        margin-bottom:13px;
    }

    .insight {
        background:
          linear-gradient(110deg,rgba(201,164,92,.11),rgba(20,18,14,.75));
        border:1px solid rgba(201,164,92,.23);
        border-radius:14px;
        padding:16px 19px;
        color:#D4CDBF;
        font-size:13px;
        line-height:2.05;
        margin:10px 0 16px;
        box-shadow:inset 3px 0 0 rgba(201,164,92,.45);
    }

    .footer {
        border-top:1px solid var(--line);
        margin-top:38px;
        padding-top:15px;
        color:#888174;
        font-size:10px;
        display:flex;
        justify-content:space-between;
        gap:10px;
        flex-wrap:wrap;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        font-family:Inter,sans-serif;
        font-size:13px;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        color:var(--gold2);
    }

    hr {
        border-color:rgba(201,164,92,.17)!important;
    }

    @media(max-width:900px) {
      [data-testid="stMainBlockContainer"],.block-container {
          padding-left:1rem;
          padding-right:1rem;
      }
      .hero-title { font-size:23px; }
      .brand { font-size:39px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 5. REUSABLE UI & DATA HELPERS
# ============================================================

def section(title: str, subtitle: str = "") -> None:
    st.markdown(
        f'<div class="section-title">{title}</div>'
        f'<div class="section-sub">{subtitle}</div>',
        unsafe_allow_html=True,
    )


def hero(kicker: str, title: str, description: str) -> None:
    st.markdown(
        f'<div class="eyebrow">{kicker}</div>'
        f'<div class="hero-title">{title}</div>'
        f'<div class="hero-desc">{description}</div>',
        unsafe_allow_html=True,
    )


def insight(message: str) -> None:
    st.markdown(
        f'<div class="insight">{message}</div>',
        unsafe_allow_html=True,
    )


def style_chart(fig, height: int = 380, show_legend: bool = False):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Cairo, Inter",
            color=COLORS["text"],
            size=12,
        ),
        title=dict(
            font=dict(
                size=16,
                color=COLORS["gold_light"],
            ),
            x=0.03,
        ),
        margin=dict(l=18, r=22, t=58, b=24),
        showlegend=show_legend,
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(
                color=COLORS["muted"],
                size=10,
            ),
        ),
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            tickfont=dict(
                color=COLORS["muted"],
                size=10,
            ),
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="rgba(165,178,196,.10)",
            zeroline=False,
            tickfont=dict(
                color=COLORS["muted"],
                size=10,
            ),
        ),
        hoverlabel=dict(
            bgcolor="#1B1A17",
            bordercolor=COLORS["gold"],
            font=dict(color=COLORS["text"]),
        ),
    )

    return fig


def show_chart(
    fig,
    height: int = 380,
    legend: bool = False,
) -> None:
    st.plotly_chart(
        style_chart(fig, height, legend),
        width="stretch",
        config={
            "displayModeBar": False,
            "responsive": True,
        },
    )


def download_csv(
    frame: pd.DataFrame | None,
    filename: str,
    label: str,
) -> None:
    if frame is None or frame.empty:
        return

    st.download_button(
        label=label,
        data=frame.to_csv(index=False).encode("utf-8-sig"),
        file_name=filename,
        mime="text/csv",
    )


def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series,
        errors="coerce",
    ).replace(
        [np.inf, -np.inf],
        np.nan,
    )


def read_optional_csv(
    path: Path,
    required_columns: tuple[str, ...] = (),
) -> tuple[pd.DataFrame | None, str | None]:

    if not path.exists():
        return None, f"الملف غير موجود: {path.name}"

    try:
        frame = pd.read_csv(path)

    except Exception as exc:
        return None, f"تعذرت قراءة {path.name}: {exc}"

    missing = [
        column
        for column in required_columns
        if column not in frame.columns
    ]

    if missing:
        return None, (
            f"الملف {path.name} ينقصه الأعمدة: "
            f"{', '.join(missing)}"
        )

    return frame, None


def translate_recommendation(value: str) -> str:
    text = str(value)

    translations = {
        "Reduce unnecessary AC operating hours, set a moderate temperature, and maintain regular filter cleaning.":
            "قلّلي ساعات تشغيل التكييف غير الضرورية، واضبطي درجة حرارة معتدلة، ونظّفي الفلاتر بانتظام.",

        "Schedule water heater operation only when hot water is needed and avoid unnecessary heating.":
            "شغّلي سخان المياه عند الحاجة فقط، وتجنّبي التسخين لفترات غير ضرورية.",

        "Check door seals, avoid frequent door opening, and maintain an appropriate cooling temperature.":
            "راجعي إحكام باب الثلاجة، وقلّلي فتحه المتكرر، واضبطي درجة تبريد مناسبة.",

        "Review daily operating hours and reduce unnecessary usage.":
            "راجعي ساعات التشغيل اليومية وقلّلي الاستخدام غير الضروري.",

        "Monitor this device's monthly consumption and improve its operating efficiency.":
            "تابعي الاستهلاك الشهري للجهاز وحسّني كفاءة تشغيله.",

        "Maintain efficient usage and monitor monthly electricity consumption.":
            "حافظي على الاستخدام الكفء وتابعي استهلاك الكهرباء شهريًا.",
    }

    return translations.get(text, text)


# ============================================================
# 6. SQL DATA ACCESS — MAIN PROJECT DATABASE
# ============================================================

@st.cache_data(show_spinner="جاري تحميل البيانات الحالية من SQLite...")
def load_current_data_from_database() -> pd.DataFrame:
    """
    Load the canonical current dataset from SQLite.
    CSV is not used as the analytical data source.
    """

    if not DATABASE_PATH.exists():
        raise FileNotFoundError(
            f"قاعدة البيانات غير موجودة: {DATABASE_PATH}"
        )

    query = """
        SELECT
            er.house_id,
            d.device_name AS device,
            er.watt,
            er.hours_day,
            er.kwh_month,
            er.expected_kwh_month,
            er.difference
        FROM energy_records AS er
        INNER JOIN households AS h
            ON er.house_id = h.house_id
        INNER JOIN devices AS d
            ON er.device_id = d.device_id
        ORDER BY er.house_id, d.device_name
    """

    connection = get_connection()

    try:
        frame = pd.read_sql_query(
            query,
            connection,
        )

    finally:
        connection.close()

    if frame.empty:
        raise ValueError(
            "جدول energy_records لا يحتوي على بيانات."
        )

    numeric_columns = [
        "house_id",
        "watt",
        "hours_day",
        "kwh_month",
        "expected_kwh_month",
        "difference",
    ]

    for column in numeric_columns:
        frame[column] = pd.to_numeric(
            frame[column],
            errors="coerce",
        )

    frame["device"] = (
        frame["device"]
        .astype("string")
        .str.strip()
    )

    if frame[numeric_columns].isnull().any().any():
        raise ValueError(
            "توجد قيم رقمية غير صالحة في بيانات SQLite."
        )

    if frame["device"].isna().any():
        raise ValueError(
            "توجد أسماء أجهزة مفقودة في قاعدة البيانات."
        )

    if frame.duplicated(
        subset=["house_id", "device"]
    ).any():
        raise ValueError(
            "توجد سجلات منزل وجهاز مكررة في SQLite."
        )

    return frame


@st.cache_data(show_spinner="جاري تحميل السجل التاريخي من SQLite...")
def load_history_from_database() -> pd.DataFrame:
    """
    Aggregate historical records inside SQLite.
    Returns one row per month.
    """

    if not DATABASE_PATH.exists():
        raise FileNotFoundError(
            f"قاعدة البيانات غير موجودة: {DATABASE_PATH}"
        )

    query = """
        SELECT
            forecast_month || '-01' AS date,
            SUM(kwh_month) AS kwh_month
        FROM historical_energy_records
        GROUP BY forecast_month
        ORDER BY forecast_month
    """

    connection = get_connection()

    try:
        frame = pd.read_sql_query(
            query,
            connection,
        )

    finally:
        connection.close()

    if frame.empty:
        raise ValueError(
            "جدول historical_energy_records لا يحتوي على بيانات."
        )

    frame["date"] = pd.to_datetime(
        frame["date"],
        errors="coerce",
    )

    frame["kwh_month"] = safe_numeric(
        frame["kwh_month"]
    )

    frame = frame.dropna(
        subset=["date", "kwh_month"]
    )

    return frame


@st.cache_data(show_spinner=False)
def load_database_summary() -> dict:
    query = """
        SELECT
            (SELECT COUNT(*) FROM households) AS households,
            (SELECT COUNT(*) FROM devices) AS devices,
            (SELECT COUNT(*) FROM energy_records) AS current_records,
            (SELECT COUNT(*) FROM historical_energy_records) AS historical_records
    """

    connection = get_connection()

    try:
        result = pd.read_sql_query(
            query,
            connection,
        )

    finally:
        connection.close()

    if result.empty:
        raise ValueError(
            "تعذر قراءة ملخص قاعدة البيانات."
        )

    return result.iloc[0].to_dict()


# ============================================================
# 7. SQL STUDIO — DATABASE EXPLORER
# ============================================================

@st.cache_data(show_spinner=False)
def get_database_schema() -> pd.DataFrame:
    """
    Return all user tables from SQLite.
    """

    connection = get_connection()

    try:
        query = """
            SELECT
                name AS table_name
            FROM sqlite_master
            WHERE type = 'table'
              AND name NOT LIKE 'sqlite_%'
            ORDER BY name
        """

        return pd.read_sql_query(
            query,
            connection,
        )

    finally:
        connection.close()


@st.cache_data(show_spinner=False)
def get_table_structure(table_name: str) -> pd.DataFrame:
    """
    Return column information for an allowed database table.
    """

    allowed_tables = {
        "devices",
        "households",
        "energy_records",
        "historical_energy_records",
        "forecast_runs",
        "forecast_details",
    }

    if table_name not in allowed_tables:
        raise ValueError(
            "اسم الجدول غير مسموح."
        )

    connection = get_connection()

    try:
        query = f'PRAGMA table_info("{table_name}")'

        return pd.read_sql_query(
            query,
            connection,
        )

    finally:
        connection.close()


def execute_readonly_sql(
    query: str,
    max_rows: int = 5000,
) -> tuple[pd.DataFrame, bool]:
    """
    Execute one read-only SQL query.

    Returns:
        result DataFrame
        truncated flag
    """

    query = query.strip()

    if not query:
        raise ValueError(
            "اكتبي استعلام SQL أولًا."
        )

    normalized = query.lower().lstrip()

    if not (
        normalized.startswith("select ")
        or normalized.startswith("select\n")
        or normalized.startswith("with ")
        or normalized.startswith("with\n")
    ):
        raise ValueError(
            "مسموح فقط باستعلامات SELECT وWITH "
            "لضمان عدم تعديل قاعدة البيانات."
        )

    query_without_trailing_semicolon = (
        query.rstrip().rstrip(";").strip()
    )

    if ";" in query_without_trailing_semicolon:
        raise ValueError(
            "نفّذي استعلامًا واحدًا فقط في كل مرة."
        )

    if (
        "--" in query
        or "/*" in query
        or "*/" in query
    ):
        raise ValueError(
            "تعليقات SQL غير مسموحة داخل محرر الاستعلامات."
        )

    connection = get_connection()

    try:
        connection.execute(
            "PRAGMA query_only = ON"
        )

        cursor = connection.cursor()

        cursor.execute(
            query_without_trailing_semicolon
        )

        if cursor.description is None:
            raise ValueError(
                "الاستعلام لم يُرجع جدول نتائج."
            )

        columns = [
            column[0]
            for column in cursor.description
        ]

        rows = cursor.fetchmany(
            max_rows + 1
        )

        truncated = len(rows) > max_rows

        if truncated:
            rows = rows[:max_rows]

        result = pd.DataFrame(
            rows,
            columns=columns,
        )

        return result, truncated

    finally:
        connection.close()


# ============================================================
# 8. LOAD & VALIDATE CANONICAL PROJECT DATA
# ============================================================

@st.cache_data(show_spinner="جاري تحميل البيانات والتحقق من SQLite...")
def load_base_data():

    # --------------------------------------------------------
    # 1. Read original CSV for data-quality auditing only.
    # --------------------------------------------------------

    with redirect_stdout(StringIO()):
        raw, summary = load_data()

    required = [
        "house_id",
        "device",
        "watt",
        "hours_day",
        "kwh_month",
    ]

    missing = [
        column
        for column in required
        if column not in raw.columns
    ]

    if missing:
        raise ValueError(
            f"البيانات الأساسية ينقصها الأعمدة: {missing}"
        )

    if raw.empty:
        raise ValueError(
            "ملف البيانات الأساسية لا يحتوي على سجلات."
        )

    raw_check = raw.copy()

    numeric_columns = [
        "house_id",
        "watt",
        "hours_day",
        "kwh_month",
    ]

    for column in numeric_columns:
        raw_check[column] = pd.to_numeric(
            raw_check[column],
            errors="coerce",
        )

        raw_check[column] = raw_check[column].replace(
            [np.inf, -np.inf],
            np.nan,
        )

    raw_check["device"] = (
        raw_check["device"]
        .astype("string")
        .str.strip()
    )

    raw_check["device"] = raw_check["device"].replace(
        "",
        pd.NA,
    )

    missing_cells = int(
        raw[required].isna().sum().sum()
    )

    numeric_invalid_cells = int(
        sum(
            raw_check[column].isna().sum()
            for column in numeric_columns
        )
    )

    exact_duplicates = int(
        raw.duplicated().sum()
    )

    duplicate_house_device = int(
        raw_check.duplicated(
            subset=["house_id", "device"],
            keep="first",
        ).sum()
    )

    invalid_mask = (
        (raw_check["house_id"] <= 0)
        | (raw_check["watt"] <= 0)
        | (raw_check["hours_day"] < 0)
        | (raw_check["hours_day"] > 24)
        | (raw_check["kwh_month"] < 0)
        | raw_check["device"].isna()
    )

    invalid_value_rows = int(
        invalid_mask.fillna(True).sum()
    )

    zero_hours_rows = int(
        (raw_check["hours_day"] == 0)
        .fillna(False)
        .sum()
    )

    # --------------------------------------------------------
    # 2. Validate device power against devices_summary.csv.
    # --------------------------------------------------------

    summary_required = {"device", "watt"}

    if not summary_required.issubset(summary.columns):
        raise ValueError(
            "ملف devices_summary.csv يجب أن يحتوي على "
            "العمودين device و watt."
        )

    power_reference = summary[
        ["device", "watt"]
    ].copy()

    power_reference["device"] = (
        power_reference["device"]
        .astype("string")
        .str.strip()
    )

    power_reference["watt"] = pd.to_numeric(
        power_reference["watt"],
        errors="coerce",
    )

    power_reference = (
        power_reference
        .dropna(subset=["device", "watt"])
        .drop_duplicates("device")
    )

    expected_watts = raw_check["device"].map(
        power_reference.set_index("device")["watt"]
    )

    known_device_mask = expected_watts.notna()

    power_mismatch_mask = (
        known_device_mask
        & (
            raw_check["watt"] - expected_watts
        ).abs().gt(0.01)
    )

    unknown_device_rows = int(
        (
            ~known_device_mask
            & raw_check["device"].notna()
        ).sum()
    )

    power_mismatch_rows = int(
        power_mismatch_mask.fillna(False).sum()
    )

    expected = (
        raw_check["watt"]
        * raw_check["hours_day"]
        * 30
        / 1000
    )

    energy_difference = (
        raw_check["kwh_month"] - expected
    ).abs()

    energy_mismatch_rows = int(
        (energy_difference > 0.01)
        .fillna(False)
        .sum()
    )

    # --------------------------------------------------------
    # 3. Run project's cleaning function for audit.
    # --------------------------------------------------------

    with redirect_stdout(StringIO()):
        clean_csv = inspect_data(raw)

    # --------------------------------------------------------
    # 4. Load analytical dataset from SQLite.
    # --------------------------------------------------------

    if not DATABASE_PATH.exists():
        raise FileNotFoundError(
            "قاعدة بيانات نورها غير موجودة. "
            "شغّلي database initialization وload_all_data أولًا."
        )

    df = load_current_data_from_database()

    if len(df) != len(clean_csv):
        raise ValueError(
            "عدد السجلات في SQLite لا يطابق ناتج تنظيف CSV. "
            f"SQLite: {len(df):,} | "
            f"Clean CSV: {len(clean_csv):,}. "
            "راجعي تحميل البيانات إلى قاعدة البيانات."
        )

    quality = {
        "raw_rows": len(raw),
        "clean_rows": len(df),
        "removed_rows": len(raw) - len(clean_csv),
        "missing_cells": missing_cells,
        "numeric_invalid_cells": numeric_invalid_cells,
        "exact_duplicates": exact_duplicates,
        "duplicate_house_device": duplicate_house_device,
        "invalid_value_rows": invalid_value_rows,
        "zero_hours_rows": zero_hours_rows,
        "unknown_device_rows": unknown_device_rows,
        "power_mismatch_rows": power_mismatch_rows,
        "energy_mismatch_rows": energy_mismatch_rows,
        "max_energy_difference": (
            float(energy_difference.max())
            if energy_difference.notna().any()
            else 0.0
        ),
    }

    return raw, df, summary, quality


# ============================================================
# 9. INITIAL DATA LOADING
# ============================================================

try:
    raw_df, df, device_summary_df, quality = load_base_data()

    history_df = load_history_from_database()

    database_summary = load_database_summary()

except Exception as exc:
    st.error(
        f"تعذّر تحميل البيانات من قاعدة بيانات نورها: {exc}"
    )
    st.exception(exc)
    st.stop()


# ============================================================
# 10. ANALYSIS & RECOMMENDATIONS
# ============================================================

try:
    with redirect_stdout(StringIO()):

        analysis = analyze_households(df)

        recommendations_df = generate_recommendations(
            analysis
        )

        savings = estimate_energy_savings(
            analysis["high_houses_data"]
        )

except Exception as exc:
    st.error(
        f"تعذّر إكمال التحليل: {exc}"
    )
    st.exception(exc)
    st.stop()


# ============================================================
# 11. CORE METRICS
# ============================================================

house_consumption = (
    analysis["house_consumption"]
    .sort_values(ascending=False)
)

device_consumption = analysis["device_consumption"]
device_average = analysis["device_average"]
device_share = analysis["device_percentage"]
outliers = analysis["abnormal_houses"]
house_classification = analysis["house_classification"]
high_houses_data = analysis["high_houses_data"]
high_device_analysis = analysis["high_device_analysis"]
usage_comparison = analysis["usage_comparison"]

house_count = int(
    df["house_id"].nunique()
)

record_count = int(
    len(df)
)

device_count = int(
    df["device"].nunique()
)

total_consumption = float(
    df["kwh_month"].sum()
)

average_house = (
    float(house_consumption.mean())
    if not house_consumption.empty
    else 0.0
)

average_daily = float(
    analysis["average_daily_house_consumption"]
)

class_counts = (
    house_classification["consumption_level"]
    .value_counts()
    .reindex(
        ["Low", "Medium", "High"],
        fill_value=0,
    )
)

high_device_share = (
    high_device_analysis["contribution_percentage"]
    .sort_values(ascending=False)
)


# ============================================================
# 12. LOAD OPTIONAL FORECAST REPORTS
# ============================================================

report_specs = {
    "forecast": (
        FORECAST_FILE,
        ("forecast_kwh_month",),
    ),
    "device_forecast": (
        DEVICE_FORECAST_FILE,
        ("device", "forecast_kwh_month"),
    ),
    "house_forecast": (
        HOUSE_FORECAST_FILE,
        ("house_id", "forecast_kwh_month"),
    ),
    "model_comparison": (
        MODEL_FILE,
        ("model", "MAE"),
    ),
    "selected_model": (
        SELECTED_MODEL_FILE,
        (
            "forecast_month",
            "selected_model",
            "total_forecast_kwh",
        ),
    ),
    "test_results": (
        TEST_FILE,
        (
            "actual_kwh",
            "random_forest_prediction",
            "naive_prediction",
        ),
    ),
    "device_errors": (
        DEVICE_ERRORS_FILE,
        ("device", "rf_mae", "naive_mae"),
    ),
}

reports: dict[str, pd.DataFrame | None] = {
    "history": history_df,
}

report_warnings: list[str] = []

for key, (path, required_columns) in report_specs.items():

    frame, warning = read_optional_csv(
        path,
        required_columns,
    )

    reports[key] = frame

    if warning:
        report_warnings.append(warning)


# ============================================================
# 13. FORECAST REPORT PROCESSING
# ============================================================

forecast_df = reports["forecast"]

forecast_total = None
forecast_house_average = None
forecast_month_label = "غير متاح"
forecast_model_name = "غير متاح"
forecast_consistency_note = None

forecast_detail_total = None
forecast_summary_total = None

if forecast_df is not None and not forecast_df.empty:

    forecast_df = forecast_df.copy()

    forecast_df["forecast_kwh_month"] = safe_numeric(
        forecast_df["forecast_kwh_month"]
    )

    forecast_df = forecast_df.dropna(
        subset=["forecast_kwh_month"]
    )

    if not forecast_df.empty:

        forecast_total = float(
            forecast_df["forecast_kwh_month"].sum()
        )

        forecast_detail_total = forecast_total

        if "date" in forecast_df.columns:

            dates = pd.to_datetime(
                forecast_df["date"],
                errors="coerce",
            ).dropna()

            if not dates.empty:
                forecast_month_label = (
                    dates.max().strftime("%B %Y")
                )

        if "selected_model" in forecast_df.columns:

            names = (
                forecast_df["selected_model"]
                .dropna()
                .astype(str)
                .unique()
            )

            if len(names) == 1:
                forecast_model_name = names[0]


selected_model_df = reports["selected_model"]

if (
    selected_model_df is not None
    and not selected_model_df.empty
):

    selected_row = selected_model_df.iloc[0]

    if pd.notna(
        selected_row.get("total_forecast_kwh")
    ):

        forecast_summary_total = float(
            selected_row["total_forecast_kwh"]
        )

        if forecast_total is None:
            forecast_total = forecast_summary_total

        elif not np.isclose(
            forecast_total,
            forecast_summary_total,
            rtol=1e-5,
            atol=0.05,
        ):
            forecast_consistency_note = (
                "إجمالي ملف التوقع التفصيلي لا يطابق إجمالي "
                "ملخص النموذج المختار؛ راجعي ملفات التقارير."
            )

    if pd.notna(
        selected_row.get("average_per_house_kwh")
    ):
        forecast_house_average = float(
            selected_row["average_per_house_kwh"]
        )

    if pd.notna(
        selected_row.get("forecast_month")
    ):
        try:
            forecast_month_label = (
                pd.Period(
                    str(selected_row["forecast_month"]),
                    freq="M",
                )
                .to_timestamp()
                .strftime("%B %Y")
            )

        except Exception:
            forecast_month_label = str(
                selected_row["forecast_month"]
            )

    if pd.notna(
        selected_row.get("selected_model")
    ):
        forecast_model_name = str(
            selected_row["selected_model"]
        )


house_forecast = reports["house_forecast"]

if (
    house_forecast is not None
    and not house_forecast.empty
):

    values = safe_numeric(
        house_forecast["forecast_kwh_month"]
    ).dropna()

    if not values.empty:

        calculated_average = float(
            values.mean()
        )

        if forecast_house_average is None:
            forecast_house_average = calculated_average

        elif not np.isclose(
            calculated_average,
            forecast_house_average,
            rtol=1e-4,
            atol=0.05,
        ):
            forecast_consistency_note = (
                "متوسط توقعات المنازل لا يطابق متوسط الملخص "
                "المحفوظ؛ راجعي ملفات التقارير."
            )


# Cross-check forecast reports.

if forecast_total is not None:

    for report_key, report_column, report_label in [
        (
            "device_forecast",
            "forecast_kwh_month",
            "تقرير الأجهزة",
        ),
        (
            "house_forecast",
            "forecast_kwh_month",
            "تقرير المنازل",
        ),
    ]:

        check_frame = reports.get(report_key)

        if (
            check_frame is not None
            and report_column in check_frame.columns
        ):

            check_total = safe_numeric(
                check_frame[report_column]
            ).sum()

            if not np.isclose(
                float(check_total),
                forecast_total,
                rtol=1e-5,
                atol=0.05,
            ):
                forecast_consistency_note = (
                    f"إجمالي {report_label} لا يطابق إجمالي "
                    "ملف التوقع التفصيلي."
                )


if (
    forecast_total is not None
    and forecast_house_average is None
    and house_count
):
    forecast_house_average = (
        forecast_total / house_count
    )


if forecast_model_name == "Naive Forecast":
    forecast_model_display = "Last-Month Naive Forecast"
else:
    forecast_model_display = forecast_model_name


# ============================================================
# 14. SIDEBAR
# ============================================================

PAGES = [
    "Overview",
    "Device Intelligence",
    "Household Insights",
    "Forecasting",
    "Smart Recommendations",
    "Data Explorer",
    "SQL Studio",
]

with st.sidebar:

    st.markdown(
        '<div class="brand">نورها</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="brand-sub">HOME ENERGY INTELLIGENCE</div>',
        unsafe_allow_html=True,
    )

    st.divider()

    st.caption("NAVIGATION")

    page = st.radio(
        "Navigate",
        PAGES,
        label_visibility="collapsed",
    )

    st.divider()

    st.caption("DATASET SNAPSHOT")

    st.metric(
        "Households",
        f"{house_count:,}",
    )

    st.metric(
        "Device records",
        f"{record_count:,}",
    )

    st.metric(
        "Device categories",
        f"{device_count:,}",
    )

    st.divider()

    st.caption("DATABASE STATUS")
    st.caption("SQLite Connected")

    st.caption(
        f"Historical records: "
        f"{int(database_summary['historical_records']):,}"
    )

    st.divider()

    st.caption("SOFTWARE DEVELOPMENT & R&D")
    st.caption("Analytical Prototype | Egypt")


# ============================================================
# 15. COMMON HEADER
# ============================================================

header_left, header_right = st.columns([4, 1])

with header_left:

    st.markdown(
        '<div class="eyebrow">نورها / ذكاء استهلاك الطاقة</div>',
        unsafe_allow_html=True,
    )

    st.caption(
        "تحليل استهلاك المنازل • مؤشرات مبنية على البيانات"
    )

with header_right:

    st.markdown(
        '<div style="text-align:right;color:#91B69B;'
        'font-size:11px;font-weight:800;padding-top:8px;">'
        '● SQLite متصلة</div>',
        unsafe_allow_html=True,
    )


# ============================================================
# PAGE 1 — OVERVIEW
# ============================================================

if page == "Overview":

    hero(
        "نظرة عامة / 01",
        "صورة أوضح لاستهلاك الطاقة في المنازل",
        "نورها بتحوّل بيانات استهلاك الأجهزة المنزلية إلى "
        "مؤشرات وتحليلات تساعد على فهم الاستهلاك، ومقارنة "
        "المنازل، واكتشاف الأجهزة الأكثر مساهمة في استخدام الطاقة.",
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "عدد المنازل",
        f"{house_count:,}",
        "معرّفات منازل فريدة",
    )

    c2.metric(
        "سجلات الأجهزة",
        f"{record_count:,}",
        "سجل لكل منزل وجهاز",
    )

    c3.metric(
        "فئات الأجهزة",
        f"{device_count:,}",
        "أنواع الأجهزة في البيانات",
    )

    c4.metric(
        "متوسط استهلاك المنزل",
        f"{average_house:,.1f} kWh",
        "شهريًا",
    )

    insight(
        f"<b>تركيب مجموعة البيانات:</b> "
        f"{house_count:,} منزل × {device_count} فئات أجهزة "
        f"= {record_count:,} سجل. "
        "الاستهلاك محسوب من قدرة الجهاز وساعات تشغيله، "
        "وليس قراءة مباشرة من عداد كهرباء فعلي."
    )

    section(
        "نظرة عامة على استهلاك الطاقة",
        "متوسط استهلاك الأجهزة وتوزيع المنازل",
    )

    left, right = st.columns([1.35, 1])

    with left:

        fig = px.bar(
            x=device_average.index,
            y=device_average.values,
            labels={
                "x": "الجهاز",
                "y": "متوسط الاستهلاك الشهري (كيلووات ساعة)",
            },
            title="متوسط الاستهلاك الشهري لكل جهاز",
        )

        fig.update_traces(
            marker_color=COLORS["gold"],
            hovertemplate=(
                "<b>%{x}</b><br>%{y:.2f} kWh<extra></extra>"
            ),
        )

        show_chart(fig, 390)

    with right:

        fig = go.Figure(
            go.Pie(
                labels=["منخفض", "متوسط", "مرتفع"],
                values=class_counts.values,
                hole=0.68,
                marker=dict(
                    colors=[
                        "#665B43",
                        "#C6A35F",
                        "#8A6334",
                    ],
                    line=dict(
                        color=COLORS["background"],
                        width=3,
                    ),
                ),
                hovertemplate=(
                    "%{label}<br>%{value} منزل<br>"
                    "%{percent}<extra></extra>"
                ),
            )
        )

        fig.add_annotation(
            text=(
                f"<b>{house_count:,}</b><br>"
                '<span style="font-size:10px">منزل</span>'
            ),
            x=.5,
            y=.5,
            showarrow=False,
            font=dict(
                size=21,
                color=COLORS["gold_light"],
            ),
        )

        fig.update_layout(
            title="التوزيع النسبي لمجموعات الاستهلاك"
        )

        show_chart(fig, 390)

    section(
        "أهم النتائج",
        "إشارات أساسية مستخرجة من البيانات",
    )

    top_device = (
        str(device_average.index[0])
        if not device_average.empty
        else "—"
    )

    top_avg = (
        float(device_average.iloc[0])
        if not device_average.empty
        else 0.0
    )

    top_share = (
        float(device_share.get(top_device, 0))
        if top_device != "—"
        else 0.0
    )

    k1, k2, k3 = st.columns(3)

    k1.metric(
        "أعلى متوسط استهلاك لجهاز",
        top_device,
        f"{top_avg:.2f} kWh شهريًا",
    )

    k2.metric(
        "أكبر مساهمة في الاستهلاك",
        f"{top_share:.1f}%",
        top_device,
    )

    k3.metric(
        "منازل مرشحة للمراجعة الإحصائية",
        f"{len(outliers):,}",
        "وفق طريقة IQR",
    )

    section(
        "أعلى المنازل استهلاكًا",
        "ترتيب أعلى 10 منازل حسب الاستهلاك الشهري",
    )

    top_houses = (
        house_consumption.head(10)
        .sort_values()
    )

    fig = px.bar(
        x=top_houses.values,
        y=top_houses.index.astype(str),
        orientation="h",
        labels={
            "x": "الاستهلاك الشهري (كيلووات ساعة)",
            "y": "رقم المنزل",
        },
        title="أعلى 10 منازل استهلاكًا",
    )

    fig.update_traces(
        marker_color=COLORS["gold"],
        hovertemplate=(
            "المنزل %{y}<br>%{x:.2f} kWh<extra></extra>"
        ),
    )

    show_chart(fig, 410)

    st.caption(
        "تصنيفات منخفض/متوسط/مرتفع مبنية على أثلاث "
        "التوزيع النسبي. والقيم التي ترصدها IQR تحتاج "
        "مراجعة ولا تثبت وحدها وجود عطل."
    )


# ============================================================
# PAGE 2 — DEVICE INTELLIGENCE
# ============================================================

elif page == "Device Intelligence":

    hero(
        "تحليل الأجهزة / 02",
        "افهمي الأجهزة الأكثر تأثيرًا في الاستهلاك",
        "تحليل متوسط الاستهلاك الشهري، وإجمالي الطاقة، "
        "ونسبة مساهمة كل جهاز، ومتوسط ساعات التشغيل اليومية.",
    )

    available_devices = sorted(
        df["device"].dropna().unique().tolist()
    )

    selected_devices = st.multiselect(
        "اختاري الأجهزة المطلوب تحليلها",
        available_devices,
        default=available_devices,
    )

    if not selected_devices:

        st.info(
            "اختاري فئة جهاز واحدة على الأقل لعرض التحليل."
        )

    else:

        view = df[
            df["device"].isin(selected_devices)
        ]

        avg = (
            view.groupby("device")["kwh_month"]
            .mean()
            .sort_values(ascending=False)
        )

        totals = (
            view.groupby("device")["kwh_month"]
            .sum()
            .sort_values(ascending=False)
        )

        shares = (
            totals / totals.sum() * 100
            if totals.sum() > 0
            else totals * 0
        )

        a, b, c = st.columns(3)

        a.metric(
            "عدد الأجهزة المختارة",
            f"{len(selected_devices):,}",
        )

        b.metric(
            "متوسط الاستهلاك للسجل",
            f"{view['kwh_month'].mean():.2f} kWh",
        )

        c.metric(
            "إجمالي استهلاك الأجهزة المختارة",
            f"{view['kwh_month'].sum():,.1f} kWh",
        )

        section(
            "ترتيب الأجهزة",
            "متوسط الاستهلاك الشهري لكل منزل",
        )

        fig = px.bar(
            x=avg.values,
            y=avg.index,
            orientation="h",
            labels={
                "x": "متوسط الاستهلاك الشهري (كيلووات ساعة)",
                "y": "الجهاز",
            },
            title="ترتيب الأجهزة حسب متوسط الاستهلاك",
        )

        fig.update_traces(
            marker_color=COLORS["gold"],
            hovertemplate=(
                "%{y}<br>%{x:.2f} kWh<extra></extra>"
            ),
        )

        show_chart(
            fig,
            max(370, len(avg) * 45),
        )

        left, right = st.columns(2)

        with left:

            fig = px.pie(
                names=shares.index,
                values=shares.values,
                hole=.58,
                title="نسبة مساهمة الأجهزة المختارة",
            )

            fig.update_traces(
                textinfo="percent",
                marker=dict(
                    line=dict(
                        color=COLORS["background"],
                        width=2,
                    )
                ),
            )

            show_chart(fig, 390)

        with right:

            hours = (
                view.groupby("device")["hours_day"]
                .mean()
                .sort_values()
            )

            fig = px.bar(
                x=hours.values,
                y=hours.index,
                orientation="h",
                labels={
                    "x": "متوسط ساعات التشغيل يوميًا",
                    "y": "الجهاز",
                },
                title="متوسط ساعات التشغيل اليومية",
            )

            fig.update_traces(
                marker_color=COLORS["blue"]
            )

            show_chart(fig, 390)

        section(
            "جدول مقارنة الأجهزة",
            "المتوسطات والإجماليات ونسب المساهمة",
        )

        table = pd.DataFrame({
            "متوسط الاستهلاك الشهري (kWh)": avg,
            "إجمالي الاستهلاك (kWh)": totals,
            "نسبة المساهمة (%)": shares,
            "متوسط ساعات التشغيل يوميًا":
                view.groupby("device")["hours_day"].mean(),
        }).round(2)

        st.dataframe(
            table,
            width="stretch",
        )

        download_csv(
            table.reset_index().rename(
                columns={"device": "الجهاز"}
            ),
            "nowarha_device_analysis.csv",
            "تحميل تحليل الأجهزة",
        )


# ============================================================
# PAGE 3 — HOUSEHOLD INSIGHTS
# ============================================================

elif page == "Household Insights":

    hero(
        "تحليل المنازل / 03",
        "اكتشفي الاختلافات بين المنازل",
        "تحليل توزيع الاستهلاك، ومقارنة مستويات المنازل، "
        "وتحديد الحالات التي تستحق مراجعة إضافية.",
    )

    a, b, c = st.columns(3)

    a.metric(
        "مجموعة الاستهلاك المنخفض",
        f"{class_counts['Low']:,}",
        "الثلث الأقل نسبيًا",
    )

    b.metric(
        "مجموعة الاستهلاك المتوسط",
        f"{class_counts['Medium']:,}",
        "الثلث الأوسط نسبيًا",
    )

    c.metric(
        "مجموعة الاستهلاك المرتفع",
        f"{class_counts['High']:,}",
        "الثلث الأعلى نسبيًا",
    )

    left, right = st.columns(2)

    with left:

        fig = px.histogram(
            x=house_consumption.values,
            nbins=30,
            labels={
                "x": "الاستهلاك الشهري (كيلووات ساعة)",
                "y": "عدد المنازل",
            },
            title="توزيع استهلاك المنازل",
        )

        fig.update_traces(
            marker_color=COLORS["gold"],
            marker_line_color=COLORS["background"],
            marker_line_width=1,
        )

        show_chart(fig, 390)

    with right:

        fig = px.box(
            y=house_consumption.values,
            points="outliers",
            labels={
                "y": "الاستهلاك الشهري (كيلووات ساعة)"
            },
            title="مدى تباين استهلاك المنازل",
        )

        fig.update_traces(
            marker_color=COLORS["gold"],
            line_color=COLORS["gold"],
            fillcolor="rgba(201,164,92,.15)",
        )

        show_chart(fig, 390)

    section(
        "أعلى المنازل استهلاكًا",
        "أعلى 15 منزلًا حسب الاستهلاك الشهري",
    )

    top = (
        house_consumption.head(15)
        .sort_values()
    )

    fig = px.bar(
        x=top.values,
        y=top.index.astype(str),
        orientation="h",
        labels={
            "x": "الاستهلاك الشهري (كيلووات ساعة)",
            "y": "رقم المنزل",
        },
        title="أعلى 15 منزلًا",
    )

    fig.update_traces(
        marker_color=COLORS["gold"]
    )

    show_chart(fig, 460)

    section(
        "مراجعة القيم الشاذة إحصائيًا",
        "طريقة المدى الربيعي IQR",
    )

    st.metric(
        "عدد المنازل المرصودة إحصائيًا",
        f"{len(outliers):,}",
    )

    outlier_table = (
        outliers
        .rename("الاستهلاك الشهري (kWh)")
        .to_frame()
        .rename_axis("رقم المنزل")
        .reset_index()
    )

    st.dataframe(
        outlier_table,
        width="stretch",
        hide_index=True,
    )

    download_csv(
        outlier_table,
        "nowarha_outliers.csv",
        "تحميل المنازل المرصودة",
    )

    insight(
        "طريقة IQR أداة للفحص الإحصائي؛ المنزل المرصود "
        "يستحق المراجعة، لكن ذلك لا يعني تلقائيًا وجود "
        "عطل كهربائي أو استهلاك غير طبيعي مؤكد."
    )

    section(
        "ملف المنازل مرتفعة الاستهلاك",
        "مساهمة الأجهزة داخل المجموعة الأعلى استهلاكًا",
    )

    if not high_device_share.empty:

        profile = high_device_share.sort_values()

        fig = px.bar(
            x=profile.values,
            y=profile.index,
            orientation="h",
            labels={
                "x": "نسبة المساهمة (%)",
                "y": "الجهاز",
            },
            title=(
                "مساهمة كل جهاز داخل المنازل "
                "مرتفعة الاستهلاك"
            ),
        )

        fig.update_traces(
            marker_color=COLORS["gold"]
        )

        show_chart(fig, 390)

    else:
        st.info(
            "لا توجد سجلات متاحة لمجموعة الاستهلاك المرتفع."
        )


# ============================================================
# PAGE 4 — FORECASTING
# ============================================================

elif page == "Forecasting":

    hero(
        "التنبؤ بالطاقة / 04",
        "من البيانات التاريخية إلى الطلب المتوقع",
        "عرض السجل التاريخي الاصطناعي وتوقع ديسمبر 2026، "
        "مع تحليل النتائج حسب الجهاز والمنزل ومقارنة أداء النماذج.",
    )

    insight(
        "<b>تنبيه بشأن مصدر البيانات:</b> البيانات التاريخية "
        "والتوقعات في هذا النموذج اصطناعية (Synthetic Data)، "
        "وتُستخدم لتجربة التحليل الزمني وتقييم النماذج. "
        "وهي لا تمثل قراءات فعلية من عدادات كهرباء المنازل."
    )

    section(
        "التوقع المستقبلي",
        f"التوقع للشهر: {forecast_month_label}",
    )

    if forecast_total is not None:

        a, b, c, d = st.columns(4)

        a.metric(
            "شهر التوقع",
            forecast_month_label,
        )

        b.metric(
            "إجمالي الاستهلاك المتوقع",
            f"{forecast_total:,.1f} kWh",
        )

        c.metric(
            "متوسط الاستهلاك لكل منزل",
            (
                f"{forecast_house_average:,.2f} kWh"
                if forecast_house_average is not None
                else "غير متاح"
            ),
        )

        d.metric(
            "النموذج المختار",
            forecast_model_display,
        )

        if forecast_consistency_note:
            st.warning(forecast_consistency_note)

        else:
            st.caption(
                "تم التحقق من تطابق إجمالي التوقع مع ملخص "
                "النموذج وتقريري الأجهزة والمنازل."
            )

    else:
        st.warning(
            "ملف التوقع النهائي غير متاح أو لا يحتوي على قيم صالحة."
        )

    section(
        "الاستهلاك التاريخي مقارنة بالتوقع",
        "الاتجاه الشهري وإظهار الشهر المتوقع منفصلًا",
    )

    if history_df is not None and not history_df.empty:

        monthly = (
            history_df
            .assign(
                month_period=history_df["date"].dt.to_period("M")
            )
            .groupby(
                "month_period",
                as_index=False,
            )["kwh_month"]
            .sum()
        )

        monthly["month"] = (
            monthly["month_period"].dt.to_timestamp()
        )

        monthly = monthly.sort_values("month")

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=monthly["month"],
                y=monthly["kwh_month"],
                mode="lines+markers",
                name="الاستهلاك التاريخي",
                line=dict(
                    color=COLORS["gold"],
                    width=3,
                ),
                marker=dict(
                    size=7,
                    color=COLORS["gold_light"],
                ),
                hovertemplate=(
                    "%{x|%B %Y}<br>"
                    "تاريخي: %{y:,.1f} kWh<extra></extra>"
                ),
            )
        )

        if forecast_total is not None and not monthly.empty:

            last_date = monthly["month"].max()

            last_value = float(
                monthly.iloc[-1]["kwh_month"]
            )

            try:
                target_date = (
                    pd.Period(
                        forecast_month_label,
                        freq="M",
                    ).to_timestamp()
                )

            except Exception:
                target_date = (
                    last_date + pd.offsets.MonthBegin(1)
                )

            fig.add_trace(
                go.Scatter(
                    x=[last_date, target_date],
                    y=[last_value, forecast_total],
                    mode="lines+markers",
                    name="التوقع المستقبلي",
                    line=dict(
                        color=COLORS["green"],
                        width=3,
                        dash="dash",
                    ),
                    marker=dict(
                        size=[7, 12],
                        color=COLORS["green"],
                    ),
                    hovertemplate=(
                        "%{x|%B %Y}<br>"
                        "متوقع: %{y:,.1f} kWh<extra></extra>"
                    ),
                )
            )

        fig.update_layout(
            title=(
                "إجمالي الاستهلاك التاريخي "
                "والتوقع المستقبلي"
            ),
            xaxis_title="الشهر",
            yaxis_title="إجمالي الاستهلاك (كيلووات ساعة)",
            hovermode="x unified",
            showlegend=True,
        )

        show_chart(fig, 440, True)

        st.caption(
            "الخط الذهبي يعرض إجمالي السجل التاريخي، "
            "والخط الأخضر المتقطع يعرض قيمة التوقع للشهر المستهدف."
        )

        if forecast_total is not None and last_value != 0:

            change_pct = (
                (forecast_total - last_value)
                / last_value
                * 100
            )

            if change_pct > 0:

                insight(
                    "التوقع أعلى من إجمالي آخر شهر تاريخي "
                    f"بنسبة <b>{change_pct:.2f}%</b>."
                )

            elif change_pct < 0:

                insight(
                    "التوقع أقل من إجمالي آخر شهر تاريخي "
                    f"بنسبة <b>{abs(change_pct):.2f}%</b>."
                )

            else:

                insight(
                    "التوقع يساوي تقريبًا إجمالي آخر شهر "
                    "في السجل التاريخي."
                )

    else:
        st.warning(
            "السجل التاريخي من SQLite غير موجود أو لا يحتوي "
            "على سجلات صالحة."
        )

    # DEVICE FORECAST

    section(
        "التوقع حسب الجهاز",
        "إجمالي الطاقة المتوقع لكل فئة جهاز",
    )

    device_forecast = reports["device_forecast"]

    if (
        device_forecast is not None
        and not device_forecast.empty
    ):

        dv = device_forecast.copy()

        dv["forecast_kwh_month"] = safe_numeric(
            dv["forecast_kwh_month"]
        )

        dv = (
            dv
            .dropna(subset=["forecast_kwh_month"])
            .sort_values("forecast_kwh_month")
        )

        if not dv.empty:

            fig = px.bar(
                dv,
                x="forecast_kwh_month",
                y="device",
                orientation="h",
                text="forecast_kwh_month",
                labels={
                    "device": "الجهاز",
                    "forecast_kwh_month":
                        "الاستهلاك المتوقع (كيلووات ساعة)",
                },
                title="التوقع الشهري حسب الجهاز",
            )

            fig.update_traces(
                marker_color=COLORS["gold"],
                texttemplate="%{text:,.0f}",
                textposition="outside",
                cliponaxis=False,
            )

            show_chart(
                fig,
                max(380, len(dv) * 43),
            )

            dv_display = dv.rename(
                columns={
                    "device": "الجهاز",
                    "forecast_kwh_month":
                        "الاستهلاك المتوقع (kWh)",
                }
            )

            st.dataframe(
                dv_display,
                width="stretch",
                hide_index=True,
            )

            download_csv(
                dv_display,
                "nowarha_device_forecast.csv",
                "تحميل توقعات الأجهزة",
            )

        else:
            st.info(
                "لا توجد قيم صالحة في تقرير توقعات الأجهزة."
            )

    else:
        st.info(
            "تقرير توقعات الأجهزة غير متاح."
        )

    # HOUSEHOLD FORECAST

    section(
        "التوقع حسب المنزل",
        "المنازل الأعلى استهلاكًا وفق توقعات ديسمبر",
    )

    house_forecast = reports["house_forecast"]

    if (
        house_forecast is not None
        and not house_forecast.empty
    ):

        hv = house_forecast.copy()

        hv["forecast_kwh_month"] = safe_numeric(
            hv["forecast_kwh_month"]
        )

        hv["house_id"] = safe_numeric(
            hv["house_id"]
        )

        hv = hv.dropna(
            subset=["house_id", "forecast_kwh_month"]
        )

        if not hv.empty:

            totals = hv.groupby("house_id")[
                "forecast_kwh_month"
            ].sum()

            a, b, c = st.columns(3)

            a.metric(
                "عدد المنازل المتوقعة",
                f"{totals.size:,}",
            )

            b.metric(
                "متوسط التوقع للمنزل",
                f"{totals.mean():,.2f} kWh",
            )

            c.metric(
                "أعلى توقع لمنزل",
                f"{totals.max():,.2f} kWh",
                f"المنزل {totals.idxmax():g}",
            )

            top_hv = (
                totals.nlargest(15)
                .sort_values()
                .rename("forecast_kwh_month")
                .reset_index()
            )

            fig = px.bar(
                top_hv,
                x="forecast_kwh_month",
                y="house_id",
                orientation="h",
                labels={
                    "house_id": "رقم المنزل",
                    "forecast_kwh_month":
                        "الاستهلاك المتوقع (kWh)",
                },
                title=(
                    "أعلى 15 منزلًا في الاستهلاك المتوقع"
                ),
            )

            fig.update_traces(
                marker_color=COLORS["blue"]
            )

            show_chart(fig, 440)

            all_hv = (
                totals
                .sort_values(ascending=False)
                .rename("forecast_kwh_month")
                .reset_index()
                .rename(
                    columns={
                        "house_id": "رقم المنزل",
                        "forecast_kwh_month":
                            "الاستهلاك المتوقع (kWh)",
                    }
                )
            )

            with st.expander(
                "عرض توقعات جميع المنازل"
            ):

                st.dataframe(
                    all_hv,
                    width="stretch",
                    hide_index=True,
                )

                download_csv(
                    all_hv,
                    "nowarha_household_forecast.csv",
                    "تحميل توقعات جميع المنازل",
                )

        else:
            st.info(
                "لا توجد توقعات صالحة للمنازل."
            )

    else:
        st.info(
            "تقرير توقعات المنازل غير متاح."
        )

    # MODEL COMPARISON

    section(
        "تقييم أداء النماذج",
        "مقارنة نتائج الاختبار المحفوظة — تقييم خطوة واحدة",
    )

    comparison = reports["model_comparison"]

    if (
        comparison is not None
        and not comparison.empty
    ):

        comp = comparison.copy()

        for metric in ["MAE", "RMSE", "R2", "MSE"]:

            if metric in comp.columns:
                comp[metric] = safe_numeric(
                    comp[metric]
                )

        if (
            "MAE" in comp.columns
            and "model" in comp.columns
        ):

            fig = px.bar(
                comp,
                x="model",
                y="MAE",
                color="model",
                text="MAE",
                title=(
                    "متوسط الخطأ المطلق MAE — الأقل أفضل"
                ),
                labels={
                    "model": "النموذج",
                    "MAE": "متوسط الخطأ المطلق",
                },
            )

            fig.update_traces(
                texttemplate="%{text:.2f}",
                textposition="outside",
                cliponaxis=False,
            )

            fig.update_layout(
                showlegend=False
            )

            show_chart(fig, 360)

            valid = comp.dropna(
                subset=["MAE"]
            )

            if not valid.empty:

                best = valid.loc[
                    valid["MAE"].idxmin()
                ]

                a, b, c = st.columns(3)

                a.metric(
                    "أفضل نموذج وفق MAE",
                    str(best["model"]),
                )

                b.metric(
                    "أقل MAE",
                    f"{float(best['MAE']):.4f}",
                )

                c.metric(
                    "R² للنموذج الأفضل",
                    (
                        f"{float(best['R2']):.4f}"
                        if "R2" in best
                        and pd.notna(best["R2"])
                        else "غير متاح"
                    ),
                )

        comp_display = comp.rename(
            columns={
                "model": "النموذج",
                "MAE": "MAE",
                "MSE": "MSE",
                "RMSE": "RMSE",
                "R2": "R²",
            }
        )

        st.dataframe(
            comp_display,
            width="stretch",
            hide_index=True,
        )

        download_csv(
            comp_display,
            "nowarha_model_comparison.csv",
            "تحميل مقارنة النماذج",
        )

        # Recalculate metrics from detailed test predictions.

        test_results = reports["test_results"]

        if (
            test_results is not None
            and not test_results.empty
        ):

            test_view = test_results.copy()

            actual = safe_numeric(
                test_view["actual_kwh"]
            )

            metric_rows = []

            for model_label, prediction_column in [
                (
                    "Random Forest",
                    "random_forest_prediction",
                ),
                (
                    "Naive Forecast",
                    "naive_prediction",
                ),
            ]:

                predicted = safe_numeric(
                    test_view[prediction_column]
                )

                valid = pd.DataFrame({
                    "actual": actual,
                    "predicted": predicted,
                }).dropna()

                if valid.empty:
                    continue

                errors = (
                    valid["actual"] - valid["predicted"]
                )

                denominator = float(
                    (
                        valid["actual"]
                        - valid["actual"].mean()
                    ).pow(2).sum()
                )

                r_squared = (
                    1 - float((errors ** 2).sum()) / denominator
                    if denominator > 0
                    else np.nan
                )

                metric_rows.append({
                    "النموذج": model_label,
                    "MAE المحسوب":
                        float(errors.abs().mean()),
                    "RMSE المحسوب":
                        float(np.sqrt((errors ** 2).mean())),
                    "R² المحسوب": r_squared,
                    "عدد سجلات الاختبار": len(valid),
                })

            if metric_rows:

                section(
                    "التحقق من نتائج الاختبار التفصيلية",
                    "إعادة حساب المقاييس من ملف "
                    "forecast_test_results.csv",
                )

                recalculated = pd.DataFrame(
                    metric_rows
                ).round(4)

                st.dataframe(
                    recalculated,
                    width="stretch",
                    hide_index=True,
                )

                st.caption(
                    f"عدد سجلات الاختبار في الملف: "
                    f"{len(test_view):,}. "
                    "أُعيد حساب MAE وRMSE وR² من القيم "
                    "الفعلية والتوقعات المحفوظة."
                )

                comparison_mismatches = []

                if "model" in comp.columns:

                    for _, metric_row in recalculated.iterrows():

                        saved_rows = comp[
                            comp["model"].astype(str)
                            == metric_row["النموذج"]
                        ]

                        if saved_rows.empty:

                            comparison_mismatches.append(
                                "لا يوجد صف مطابق للنموذج "
                                f"{metric_row['النموذج']}."
                            )

                            continue

                        saved = saved_rows.iloc[0]

                        for saved_col, recalculated_col in [
                            ("MAE", "MAE المحسوب"),
                            ("RMSE", "RMSE المحسوب"),
                            ("R2", "R² المحسوب"),
                        ]:

                            if (
                                saved_col in comp.columns
                                and pd.notna(saved.get(saved_col))
                                and pd.notna(
                                    metric_row.get(recalculated_col)
                                )
                            ):

                                if not np.isclose(
                                    float(saved[saved_col]),
                                    float(metric_row[recalculated_col]),
                                    rtol=1e-4,
                                    atol=0.01,
                                ):

                                    comparison_mismatches.append(
                                        f"{metric_row['النموذج']}: "
                                        f"قيمة {saved_col} المحفوظة "
                                        "لا تطابق القيمة المعاد حسابها."
                                    )

                if comparison_mismatches:

                    st.warning(
                        "مراجعة تقرير المقارنة: "
                        + " ".join(comparison_mismatches)
                    )

                else:

                    st.success(
                        "تمت مطابقة مقاييس الاختبار المعاد "
                        "حسابها مع تقرير مقارنة النماذج المحفوظ."
                    )

        insight(
            "نتائج MAE وRMSE وR² هنا تخص الاختبار الزمني "
            "خطوة واحدة على السجل المحجوز، وليست مقياسًا "
            "مباشرًا لقيمة توقع ديسمبر النهائية. "
            "قيمة توقع ديسمبر تُعرض منفصلة عن تقييم النموذج."
        )

    else:
        st.warning(
            "تقرير مقارنة النماذج غير متاح."
        )

    # DEVICE ERRORS

    device_errors = reports["device_errors"]

    if (
        device_errors is not None
        and not device_errors.empty
    ):

        section(
            "خطأ التوقع حسب الجهاز",
            "مقارنة MAE بين Random Forest وNaive Forecast",
        )

        err = device_errors.copy()

        err["rf_mae"] = safe_numeric(
            err["rf_mae"]
        )

        err["naive_mae"] = safe_numeric(
            err["naive_mae"]
        )

        long = err.melt(
            id_vars="device",
            value_vars=["rf_mae", "naive_mae"],
            var_name="النموذج",
            value_name="MAE",
        )

        long["النموذج"] = long["النموذج"].replace({
            "rf_mae": "Random Forest",
            "naive_mae": "Naive Forecast",
        })

        long = long.dropna(
            subset=["MAE"]
        )

        if not long.empty:

            fig = px.bar(
                long,
                x="device",
                y="MAE",
                color="النموذج",
                barmode="group",
                title="مقارنة خطأ التوقع لكل جهاز",
                labels={
                    "device": "الجهاز",
                    "MAE": "متوسط الخطأ المطلق",
                },
            )

            show_chart(fig, 420, True)

    # METHODOLOGY

    section(
        "كيف نقرأ التوقع؟",
        "المنهجية والحدود",
    )

    insight(
        "<b>1. البيانات التاريخية:</b> سجل اصطناعي يغطي "
        "ديسمبر 2025 إلى نوفمبر 2026.<br><br>"
        "<b>2. التوقع المستقبلي:</b> توقع ديسمبر 2026 "
        "على مستوى كل منزل وجهاز.<br><br>"
        "<b>3. النموذج المختار:</b> Last-Month Naive Forecast؛ "
        "يستخدم استهلاك الشهر السابق لكل منزل وجهاز كتوقع "
        "للشهر التالي، وليس نموذجًا موسميًا يتعلم اتجاهًا طويل الأجل.<br><br>"
        "<b>4. تقييم النماذج:</b> MAE وRMSE يقيسان حجم الخطأ، "
        "وكلما انخفضا كان أفضل؛ وR² يوضح مقدار التباين الذي "
        "يفسره النموذج على بيانات الاختبار.<br><br>"
        "<b>5. حدود الاستخدام:</b> الأداء على بيانات اصطناعية "
        "لا يضمن الدقة نفسها عند استخدام قراءات عدادات حقيقية."
    )


# ============================================================
# PAGE 5 — SMART RECOMMENDATIONS
# ============================================================

elif page == "Smart Recommendations":

    hero(
        "التوصيات الذكية / 05",
        "حوّلي نتائج التحليل إلى خطوات عملية",
        "توصيات مبنية على مساهمة الأجهزة في المنازل مرتفعة "
        "الاستهلاك، مع سيناريو توضيحي لتقدير فرص التوفير.",
    )

    if high_houses_data.empty or recommendations_df.empty:

        st.warning(
            "لا تتوفر بيانات كافية لإنتاج توصيات "
            "للمجموعة مرتفعة الاستهلاك."
        )

    else:

        high_house_count = int(
            high_houses_data["house_id"].nunique()
        )

        estimated_saving = float(
            savings.get("estimated_saving_kwh", 0)
        )

        saving_percentage = float(
            savings.get("saving_percentage", 0)
        )

        top_device = (
            str(high_device_share.idxmax())
            if not high_device_share.empty
            else "—"
        )

        top_share = (
            float(high_device_share.max())
            if not high_device_share.empty
            else 0.0
        )

        a, b, c = st.columns(3)

        a.metric(
            "منازل المجموعة الأعلى",
            f"{high_house_count:,}",
            "الثلث الأعلى نسبيًا",
        )

        b.metric(
            "الجهاز الأعلى مساهمة",
            top_device,
            f"{top_share:.1f}% من استهلاك المجموعة",
        )

        c.metric(
            "التوفير الشهري التقديري",
            f"{estimated_saving:,.1f} kWh",
            f"{saving_percentage:.2f}% من استهلاك المجموعة",
        )

        insight(
            "<b>سيناريو تقديري:</b> يفترض تقليل تشغيل "
            "التكييف بحد أقصى ساعة واحدة يوميًا في المنازل "
            "مرتفعة الاستهلاك، لمدة 30 يومًا. الحساب يراعي "
            "ألا يتجاوز التخفيض ساعات تشغيل الجهاز الفعلية، "
            "ولا يمثل ضمانًا للتوفير الواقعي."
        )

        section(
            "مساهمة الأجهزة",
            "مؤشرات الأجهزة داخل مجموعة المنازل الأعلى استهلاكًا",
        )

        display = recommendations_df.copy()

        display["recommendation"] = (
            display["recommendation"]
            .map(translate_recommendation)
        )

        display = display.rename(
            columns={
                "device": "الجهاز",
                "contribution_percentage": "المساهمة (%)",
                "hours_difference": "فرق ساعات التشغيل",
                "consumption_difference":
                    "فرق الاستهلاك عن المتوسط",
                "priority": "الأولوية",
                "recommendation": "التوصية",
                "priority_order": "ترتيب الأولوية",
            }
        )

        display = display.drop(
            columns=["ترتيب الأولوية"],
            errors="ignore",
        )

        st.dataframe(
            display.round(2),
            width="stretch",
            hide_index=True,
        )

        download_csv(
            display,
            "nowarha_recommendations.csv",
            "تحميل التوصيات",
        )

        section(
            "أولويات التنفيذ",
            "ترتيب الأجهزة حسب أولوية المراجعة",
        )

        for _, row in display.iterrows():

            contribution_value = pd.to_numeric(
                row["المساهمة (%)"],
                errors="coerce",
            )

            contribution = (
                float(contribution_value)
                if pd.notna(contribution_value)
                else 0.0
            )

            st.markdown(
                f"**{row['الجهاز']}** · "
                f"أولوية {row['الأولوية']}"
            )

            st.progress(
                min(
                    max(contribution / 100, 0),
                    1,
                )
            )

            st.caption(
                f"{contribution:.2f}% مساهمة — "
                f"{row['التوصية']}"
            )

            st.divider()


# ============================================================
# PAGE 6 — DATA EXPLORER
# ============================================================

elif page == "Data Explorer":

    hero(
        "مستكشف البيانات / 06",
        "راجعي البيانات التي بُنيت عليها النتائج",
        "استعراض سجلات المنازل والأجهزة، ومراجعة جودة "
        "الملف الأصلي، وتحميل البيانات المستخدمة في التحليلات.",
    )

    household_ids = sorted(
        df["house_id"].dropna().unique().tolist()
    )

    if not household_ids:

        st.warning(
            "لا توجد معرّفات منازل متاحة."
        )

    else:

        selected_house = st.selectbox(
            "اختاري رقم المنزل",
            household_ids,
        )

        one_house = (
            df[df["house_id"] == selected_house]
            .sort_values(
                "kwh_month",
                ascending=False,
            )
        )

        house_total = float(
            one_house["kwh_month"].sum()
        )

        house_class = (
            str(
                house_classification.loc[
                    selected_house,
                    "consumption_level",
                ]
            )
            if selected_house in house_classification.index
            else "غير مصنف"
        )

        a, b, c = st.columns(3)

        a.metric(
            "رقم المنزل",
            str(selected_house),
        )

        b.metric(
            "الاستهلاك الشهري",
            f"{house_total:.2f} kWh",
        )

        c.metric(
            "مجموعة الاستهلاك",
            {
                "Low": "منخفض",
                "Medium": "متوسط",
                "High": "مرتفع",
            }.get(house_class, house_class),
        )

        section(
            "ملف أجهزة المنزل",
            "الاستهلاك الشهري لكل جهاز",
        )

        fig = px.bar(
            one_house,
            x="device",
            y="kwh_month",
            hover_data=["watt", "hours_day"],
            labels={
                "device": "الجهاز",
                "kwh_month": "الاستهلاك الشهري (kWh)",
            },
            title=(
                f"استهلاك أجهزة المنزل رقم {selected_house}"
            ),
        )

        fig.update_traces(
            marker_color=COLORS["gold"]
        )

        show_chart(fig, 390)

        house_display = one_house.rename(
            columns={
                "house_id": "رقم المنزل",
                "device": "الجهاز",
                "watt": "القدرة (W)",
                "hours_day": "ساعات التشغيل يوميًا",
                "kwh_month": "الاستهلاك الشهري (kWh)",
                "expected_kwh_month":
                    "الاستهلاك المحسوب (kWh)",
                "difference": "فرق التحقق (kWh)",
            }
        )

        st.dataframe(
            house_display,
            width="stretch",
            hide_index=True,
        )

        download_csv(
            one_house,
            f"nowarha_household_{selected_house}.csv",
            "تحميل سجلات المنزل",
        )

    # DATA QUALITY

    section(
        "مراجعة جودة البيانات",
        "مؤشرات الملف الأصلي قبل التنظيف وبعده",
    )

    q1, q2, q3, q4 = st.columns(4)

    q1.metric(
        "عدد السجلات الأصلية",
        f"{quality['raw_rows']:,}",
    )

    q2.metric(
        "الخلايا المفقودة",
        f"{quality['missing_cells']:,}",
    )

    q3.metric(
        "الصفوف المكررة بالكامل",
        f"{quality['exact_duplicates']:,}",
    )

    q4.metric(
        "صفوف القيم غير الصالحة",
        f"{quality['invalid_value_rows']:,}",
    )

    q5, q6, q7, q8 = st.columns(4)

    q5.metric(
        "السجلات بعد التنظيف",
        f"{quality['clean_rows']:,}",
    )

    q6.metric(
        "السجلات المستبعدة",
        f"{quality['removed_rows']:,}",
    )

    q7.metric(
        "خلايا رقمية غير قابلة للتحويل",
        f"{quality['numeric_invalid_cells']:,}",
    )

    q8.metric(
        "تكرار المنزل والجهاز",
        f"{quality['duplicate_house_device']:,}",
    )

    q9, q10, q11 = st.columns(3)

    q9.metric(
        "سجلات لا تطابق معادلة الطاقة",
        f"{quality['energy_mismatch_rows']:,}",
        "فرق أكبر من 0.01 kWh",
    )

    q10.metric(
        "أكبر فرق عن المعادلة",
        f"{quality['max_energy_difference']:.4f} kWh",
    )

    q11.metric(
        "قدرة لا تطابق ملخص الجهاز",
        f"{quality['power_mismatch_rows']:,}",
    )

    q12, q13 = st.columns(2)

    q12.metric(
        "أجهزة غير موجودة في الملخص",
        f"{quality['unknown_device_rows']:,}",
    )

    q13.metric(
        "سجلات ساعات تشغيلها صفر",
        f"{quality['zero_hours_rows']:,}",
        "مؤشر للمراجعة وليس خطأ تلقائيًا",
    )

    insight(
        "تعرض مؤشرات الجودة خصائص الملف الأصلي، ثم ناتج "
        "دالة التنظيف المعتمدة في المشروع. تكرار "
        "(المنزل، الجهاز)، واختلاف قدرة الجهاز عن ملف "
        "الملخص، وفروق معادلة الطاقة مؤشرات منفصلة للمراجعة؛ "
        "لا نفترض أن كل مؤشر منها تم استبعاده تلقائيًا بواسطة "
        "دالة التنظيف. وساعات التشغيل الصفرية لا تُصنّف خطأ "
        "تلقائيًا قبل اعتماد سياسة التعامل معها."
    )

    # CLEAN DATASET

    with st.expander(
        "عرض مجموعة البيانات النظيفة بالكامل"
    ):

        clean_display = df.rename(
            columns={
                "house_id": "رقم المنزل",
                "device": "الجهاز",
                "watt": "القدرة (W)",
                "hours_day": "ساعات التشغيل يوميًا",
                "kwh_month": "الاستهلاك الشهري (kWh)",
                "expected_kwh_month":
                    "الاستهلاك المحسوب (kWh)",
                "difference": "فرق التحقق (kWh)",
            }
        )

        st.dataframe(
            clean_display,
            width="stretch",
            height=450,
        )

        download_csv(
            df,
            "nowarha_cleaned_dataset.csv",
            "تحميل البيانات النظيفة",
        )

    # CALCULATED DEVICE SUMMARY

    with st.expander(
        "ملخص الأجهزة المحسوب من البيانات"
    ):

        summary = (
            df.groupby("device")
            .agg(
                average_watt=("watt", "mean"),
                average_hours_day=("hours_day", "mean"),
                average_kwh_month=("kwh_month", "mean"),
                total_kwh_month=("kwh_month", "sum"),
            )
            .round(2)
            .reset_index()
            .rename(
                columns={
                    "device": "الجهاز",
                    "average_watt": "متوسط القدرة (W)",
                    "average_hours_day":
                        "متوسط ساعات التشغيل يوميًا",
                    "average_kwh_month":
                        "متوسط الاستهلاك الشهري (kWh)",
                    "total_kwh_month":
                        "إجمالي الاستهلاك (kWh)",
                }
            )
        )

        st.dataframe(
            summary,
            width="stretch",
            hide_index=True,
        )

        download_csv(
            summary,
            "nowarha_device_summary.csv",
            "تحميل ملخص الأجهزة",
        )

    # ORIGINAL DEVICE SUMMARY

    with st.expander(
        "ملف ملخص الأجهزة الأصلي"
    ):

        st.dataframe(
            device_summary_df,
            width="stretch",
            hide_index=True,
        )

        download_csv(
            device_summary_df,
            "nowarha_original_device_summary.csv",
            "تحميل ملف الملخص الأصلي",
        )

    # DATABASE INFORMATION

    with st.expander(
        "معلومات قاعدة بيانات SQLite"
    ):

        db_info = pd.DataFrame([
            {
                "العنصر": "المنازل",
                "عدد السجلات": int(
                    database_summary["households"]
                ),
            },
            {
                "العنصر": "الأجهزة",
                "عدد السجلات": int(
                    database_summary["devices"]
                ),
            },
            {
                "العنصر": "سجلات الاستهلاك الحالية",
                "عدد السجلات": int(
                    database_summary["current_records"]
                ),
            },
            {
                "العنصر": "السجلات التاريخية",
                "عدد السجلات": int(
                    database_summary["historical_records"]
                ),
            },
        ])

        st.dataframe(
            db_info,
            width="stretch",
            hide_index=True,
        )

        st.caption(
            f"Database path: {DATABASE_PATH}"
        )

        st.caption(
            "البيانات الحالية والتاريخية المعروضة في "
            "التحليلات تُقرأ من SQLite."
        )

    if report_warnings:

        with st.expander(
            "حالة ملفات التقارير الاختيارية"
        ):

            for warning in report_warnings:
                st.warning(warning)


# ============================================================
# PAGE 7 — SQL STUDIO
# ============================================================

elif page == "SQL Studio":

    hero(
        "SQL STUDIO / 07",
        "استكشفي قاعدة بيانات نورها",
        "مساحة تفاعلية لفهم هيكل قاعدة البيانات، "
        "استعراض الجداول والعلاقات، وكتابة استعلامات SQL "
        "لاستخراج المعلومات وتحليلها.",
    )

    insight(
        "<b>Database Engine:</b> SQLite &nbsp; | &nbsp;"
        "<b>Connection:</b> Active &nbsp; | &nbsp;"
        "<b>Query Mode:</b> Read Only<br>"
        "تعتمد هذه الصفحة على قاعدة البيانات الفعلية "
        "للمشروع، وتسمح باستعلامات القراءة دون تعديل "
        "أو حذف البيانات."
    )

    # --------------------------------------------------------
    # DATABASE OVERVIEW
    # --------------------------------------------------------

    section(
        "Database Overview",
        "ملخص الجداول والسجلات",
    )

    try:

        schema_df = get_database_schema()

        table_counts = []

        connection = get_connection()

        try:

            for table_name in schema_df["table_name"].tolist():

                # Names come from SQLite's own table list.
                safe_table_name = table_name.replace('"', '""')

                count_query = (
                    f'SELECT COUNT(*) AS total '
                    f'FROM "{safe_table_name}"'
                )

                count_value = pd.read_sql_query(
                    count_query,
                    connection,
                ).iloc[0]["total"]

                table_counts.append({
                    "Table": table_name,
                    "Records": int(count_value),
                })

        finally:
            connection.close()

        counts_df = pd.DataFrame(
            table_counts,
            columns=["Table", "Records"],
        )

    except Exception as exc:

        st.error(
            f"تعذّر قراءة هيكل قاعدة البيانات: {exc}"
        )

        counts_df = pd.DataFrame(
            columns=["Table", "Records"]
        )

        schema_df = pd.DataFrame(
            columns=["table_name"]
        )

    total_tables = len(counts_df)

    total_records = (
        int(counts_df["Records"].sum())
        if not counts_df.empty
        else 0
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Database Tables",
        f"{total_tables:,}",
    )

    c2.metric(
        "Total Records",
        f"{total_records:,}",
    )

    c3.metric(
        "Database Engine",
        "SQLite",
    )

    left, right = st.columns([1.1, 1])

    with left:

        st.markdown("**Database Tables**")

        st.dataframe(
            counts_df,
            width="stretch",
            hide_index=True,
        )

    with right:

        if not counts_df.empty:

            fig = px.bar(
                counts_df.sort_values("Records"),
                x="Records",
                y="Table",
                orientation="h",
                text="Records",
                title="Records per Table",
            )

            fig.update_traces(
                marker_color=COLORS["gold"],
                textposition="outside",
                cliponaxis=False,
            )

            show_chart(
                fig,
                max(300, len(counts_df) * 55),
            )

    # --------------------------------------------------------
    # TABLE STRUCTURE
    # --------------------------------------------------------

    section(
        "Table Explorer",
        "اختاري جدولًا لعرض أسماء الأعمدة وأنواع البيانات",
    )

    available_tables = (
        schema_df["table_name"].tolist()
        if not schema_df.empty
        else []
    )

    if available_tables:

        selected_table = st.selectbox(
            "Select Database Table",
            available_tables,
        )

        try:

            structure = get_table_structure(
                selected_table
            )

            st.markdown(
                f"**Structure: `{selected_table}`**"
            )

            st.dataframe(
                structure.rename(
                    columns={
                        "cid": "Column Order",
                        "name": "Column Name",
                        "type": "Data Type",
                        "notnull": "Not Null",
                        "dflt_value": "Default Value",
                        "pk": "Primary Key",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

            with st.expander(
                f"Preview — {selected_table}"
            ):

                preview_query = (
                    f'SELECT * FROM "{selected_table}" LIMIT 10'
                )

                preview_df, _ = execute_readonly_sql(
                    preview_query,
                    max_rows=10,
                )

                st.dataframe(
                    preview_df,
                    width="stretch",
                    hide_index=True,
                )

        except Exception as exc:

            st.error(
                f"تعذر عرض الجدول: {exc}"
            )

    else:

        st.warning(
            "لا توجد جداول متاحة في قاعدة البيانات."
        )

    # --------------------------------------------------------
    # DATABASE RELATIONSHIPS
    # --------------------------------------------------------

    section(
        "Database Relationships",
        "العلاقات الأساسية بين الجداول",
    )

    relationships = pd.DataFrame([
        {
            "Parent Table": "households",
            "Parent Key": "house_id",
            "Child Table": "energy_records",
            "Child Key": "house_id",
            "Relationship": "One-to-Many",
        },
        {
            "Parent Table": "devices",
            "Parent Key": "device_id",
            "Child Table": "energy_records",
            "Child Key": "device_id",
            "Relationship": "One-to-Many",
        },
        {
            "Parent Table": "households",
            "Parent Key": "house_id",
            "Child Table": "historical_energy_records",
            "Child Key": "house_id",
            "Relationship": "One-to-Many",
        },
        {
            "Parent Table": "devices",
            "Parent Key": "device_id",
            "Child Table": "historical_energy_records",
            "Child Key": "device_id",
            "Relationship": "One-to-Many",
        },
        {
            "Parent Table": "forecast_runs",
            "Parent Key": "forecast_run_id",
            "Child Table": "forecast_details",
            "Child Key": "forecast_run_id",
            "Relationship": "One-to-Many",
        },
    ])

    st.dataframe(
        relationships,
        width="stretch",
        hide_index=True,
    )

    # --------------------------------------------------------
    # SQL QUERY LIBRARY
    # --------------------------------------------------------

    section(
        "SQL Query Library",
        "استعلامات جاهزة لتجربة وتحليل قاعدة البيانات",
    )

    query_examples = {
        "اختيار أول 20 سجلًا من استهلاك الطاقة": """
SELECT *
FROM energy_records
LIMIT 20
""",

        "عدد المنازل والأجهزة والسجلات": """
SELECT
    (SELECT COUNT(*) FROM households) AS households_count,
    (SELECT COUNT(*) FROM devices) AS devices_count,
    (SELECT COUNT(*) FROM energy_records) AS energy_records_count
""",

        "إجمالي الاستهلاك حسب الجهاز": """
SELECT
    d.device_name,
    COUNT(er.record_id) AS records_count,
    ROUND(SUM(er.kwh_month), 2) AS total_kwh,
    ROUND(AVG(er.kwh_month), 2) AS average_kwh
FROM energy_records er
JOIN devices d
    ON er.device_id = d.device_id
GROUP BY d.device_id, d.device_name
ORDER BY total_kwh DESC
""",

        "أعلى 10 منازل استهلاكًا": """
SELECT
    h.house_id,
    ROUND(SUM(er.kwh_month), 2) AS total_consumption
FROM households h
JOIN energy_records er
    ON h.house_id = er.house_id
GROUP BY h.house_id
ORDER BY total_consumption DESC
LIMIT 10
""",

        "متوسط ساعات تشغيل الأجهزة": """
SELECT
    d.device_name,
    ROUND(AVG(er.hours_day), 2) AS average_hours_day
FROM energy_records er
JOIN devices d
    ON er.device_id = d.device_id
GROUP BY d.device_id, d.device_name
ORDER BY average_hours_day DESC
""",

        "مقارنة الاستهلاك الفعلي والمحسوب": """
SELECT
    COUNT(*) AS total_records,
    ROUND(AVG(er.kwh_month), 3) AS average_actual_kwh,
    ROUND(AVG(er.expected_kwh_month), 3) AS average_expected_kwh,
    ROUND(MAX(ABS(er.difference)), 4) AS maximum_difference
FROM energy_records er
""",

        "الاستهلاك التاريخي لكل شهر": """
SELECT
    forecast_month,
    ROUND(SUM(kwh_month), 2) AS total_kwh
FROM historical_energy_records
GROUP BY forecast_month
ORDER BY forecast_month
""",

        "عرض سجلات التنبؤ المحفوظة": """
SELECT
    forecast_run_id,
    forecast_month,
    selected_model,
    data_source,
    created_at
FROM forecast_runs
ORDER BY created_at DESC
LIMIT 20
""",

        "عدد سجلات التوقع حسب مستوى التوقع": """
SELECT
    forecast_level,
    COUNT(*) AS records_count,
    ROUND(AVG(predicted_kwh), 2) AS average_prediction
FROM forecast_details
GROUP BY forecast_level
ORDER BY records_count DESC
""",
    }

    selected_example = st.selectbox(
        "Choose an Example Query",
        list(query_examples.keys()),
    )

    query_text = st.text_area(
        "SQL Editor",
        value=query_examples[selected_example],
        height=240,
        key="nowarha_sql_editor",
        help=(
            "استخدمي SELECT أو WITH فقط. "
            "يمكن تنفيذ استعلام واحد في كل مرة."
        ),
    )

    run_col, reset_col = st.columns([1, 5])

    with run_col:

        run_query = st.button(
            "Run SQL Query",
            type="primary",
            use_container_width=True,
        )

    with reset_col:

        if st.button(
            "Reset Query",
            use_container_width=False,
        ):
            st.session_state["nowarha_sql_editor"] = (
                query_examples[selected_example]
            )
            st.rerun()

    if run_query:

        try:

            with st.spinner(
                "جاري تنفيذ استعلام SQL..."
            ):

                query_result, was_truncated = (
                    execute_readonly_sql(
                        query_text,
                        max_rows=5000,
                    )
                )

            st.session_state["sql_last_result"] = (
                query_result
            )

            st.session_state["sql_last_query"] = (
                query_text
            )

            st.session_state["sql_last_truncated"] = (
                was_truncated
            )

            st.session_state["sql_last_error"] = None

        except Exception as exc:

            st.session_state["sql_last_error"] = str(exc)

    # --------------------------------------------------------
    # QUERY RESULTS
    # --------------------------------------------------------

    if st.session_state.get("sql_last_error"):

        st.error(
            f"SQL Error: {st.session_state['sql_last_error']}"
        )

    if "sql_last_result" in st.session_state:

        result_df = st.session_state["sql_last_result"]

        section(
            "Query Results",
            "نتيجة آخر استعلام تم تنفيذه",
        )

        r1, r2 = st.columns(2)

        r1.metric(
            "Returned Rows",
            f"{len(result_df):,}",
        )

        r2.metric(
            "Returned Columns",
            f"{len(result_df.columns):,}",
        )

        st.dataframe(
            result_df,
            width="stretch",
            hide_index=True,
            height=400,
        )

        if st.session_state.get("sql_last_truncated"):

            st.warning(
                "تم عرض أول 5,000 سجل فقط. "
                "استخدمي LIMIT لتحديد حجم النتائج."
            )

        download_csv(
            result_df,
            "nowarha_sql_query_result.csv",
            "Download SQL Results",
        )

        with st.expander(
            "Show Executed SQL"
        ):

            st.code(
                st.session_state.get(
                    "sql_last_query",
                    "",
                ),
                language="sql",
            )

    # --------------------------------------------------------
    # SQL CAPABILITIES
    # --------------------------------------------------------

    section(
        "SQL Capabilities",
        "ما الذي يمكنك تنفيذه داخل SQL Studio؟",
    )

    capabilities = pd.DataFrame([
        {
            "Capability": "SELECT",
            "Purpose": "استخراج البيانات",
        },
        {
            "Capability": "WHERE",
            "Purpose": "تصفية السجلات",
        },
        {
            "Capability": "JOIN",
            "Purpose": "ربط الجداول",
        },
        {
            "Capability": "GROUP BY",
            "Purpose": "تجميع البيانات",
        },
        {
            "Capability": "ORDER BY",
            "Purpose": "ترتيب النتائج",
        },
        {
            "Capability": "Aggregate Functions",
            "Purpose": "SUM / AVG / COUNT / MAX / MIN",
        },
        {
            "Capability": "Subqueries",
            "Purpose": "استعلامات فرعية",
        },
    ])

    st.dataframe(
        capabilities,
        width="stretch",
        hide_index=True,
    )

    insight(
        "<b>ملاحظة:</b> محرر SQL مخصص للاستعلامات "
        "والقراءة فقط حتى لا تتغير بيانات المشروع "
        "بالخطأ. عمليات إنشاء الجداول وإدخال البيانات "
        "وتحديثها تظل ضمن وظائف إدارة قاعدة البيانات "
        "في src/database.py."
    )


# ============================================================
# 16. FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
      <span>نورها • ذكاء استهلاك الطاقة المنزلية</span>
      <span>تطوير البرمجيات والبحث والتطوير</span>
      <span>نموذج تحليلي • شفافية البيانات • SQLite</span>
    </div>
    """,
    unsafe_allow_html=True,
)




   