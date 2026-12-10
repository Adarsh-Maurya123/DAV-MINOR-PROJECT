"""Configuration constants and feature definitions for the customer analytics pipeline."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_WORKBOOK_PATH = BASE_DIR / "data" / "raw" / "07_Whos_Really_Shopping.xlsx"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
CLEANED_DATA_PATH = PROCESSED_DIR / "whos_really_shopping_cleaned.csv"
SEGMENTED_DATA_PATH = PROCESSED_DIR / "customer_segments.csv"
SUMMARY_JSON_PATH = PROCESSED_DIR / "analysis_summary.json"

MISSING_TOKENS = {
    "",
    "N/A",
    "NA",
    "n/a",
    "na",
    "null",
    "NULL",
    "?",
    "-",
    "None",
    "none",
    "nan",
    "NaN",
}

NOTE_AMBIGUOUS_TOKENS = {"??"}

FEATURE_COLUMNS = [
    "Age",
    "AnnInc_k",
    "SpendScr",
    "visits_mo",
    "AvgBasket",
    "OnlineShare_pct",
]

FEATURE_LABELS = {
    "Age": "Age (years)",
    "AnnInc_k": "Annual Income (k)",
    "SpendScr": "Spending Score (1-100)",
    "visits_mo": "Visits per Month",
    "AvgBasket": "Avg Basket (Rs.)",
    "OnlineShare_pct": "Online Share (%)",
}

ADMIN_COLUMNS = ["CustID", "note", "grp"]

DEFAULT_K = 5
K_RANGE = list(range(2, 11))
RANDOM_STATE = 42
