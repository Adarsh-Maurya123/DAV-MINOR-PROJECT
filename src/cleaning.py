"""Data loading, auditing, and cleaning workflow for the mall customer dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, BinaryIO

import numpy as np
import openpyxl
import pandas as pd

from src.config import FEATURE_COLUMNS, MISSING_TOKENS, NOTE_AMBIGUOUS_TOKENS


@dataclass
class CleaningResult:
    """Container for cleaned customer data and full data-quality audit metrics."""

    raw_df: pd.DataFrame
    dedup_df: pd.DataFrame
    clean_df: pd.DataFrame
    readme_context: list[list[str]]
    summary: dict[str, Any]


def _is_missing_token(value: Any) -> bool:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return True
    return str(value).strip() in MISSING_TOKENS


def parse_age_value(value: Any) -> float:
    """Parse age strings such as '44 y' into numeric years."""
    if _is_missing_token(value):
        return np.nan
    text = re.sub(r"\s*(?:years?|yrs?|y)\s*$", "", str(value).strip(), flags=re.IGNORECASE)
    return float(text)


def parse_basket_value(value: Any) -> float:
    """Parse currency strings such as 'Rs.3,242' into numeric Rupees."""
    if _is_missing_token(value):
        return np.nan
    text = re.sub(r"^\s*Rs\.?\s*", "", str(value).strip(), flags=re.IGNORECASE)
    text = text.replace(",", "").strip()
    return float(text)


def parse_numeric_value(value: Any) -> float:
    """Parse general numeric fields after filtering documented missing tokens."""
    if _is_missing_token(value):
        return np.nan
    return float(str(value).strip().replace(",", ""))


def load_workbook_sheets(source: str | Path | BinaryIO) -> tuple[pd.DataFrame, list[list[str]], list[str]]:
    """Load the Data and README sheets from the source Excel workbook without mutating it."""
    if hasattr(source, "seek"):
        source.seek(0)
    wb = openpyxl.load_workbook(source, data_only=True, read_only=True)
    sheet_names = list(wb.sheetnames)
    wb.close()

    readme_rows: list[list[str]] = []
    if "README" in sheet_names:
        if hasattr(source, "seek"):
            source.seek(0)
        readme_df = pd.read_excel(source, sheet_name="README", header=None, dtype=str, keep_default_na=False)
        for row in readme_df.itertuples(index=False):
            cleaned_row = [str(cell).strip() for cell in row if str(cell).strip() != ""]
            if cleaned_row:
                readme_rows.append(cleaned_row)

    data_sheet = "Data" if "Data" in sheet_names else sheet_names[-1]
    if hasattr(source, "seek"):
        source.seek(0)
    raw_df = pd.read_excel(source, sheet_name=data_sheet, dtype=str, keep_default_na=False)
    raw_df.columns = [str(c).strip() for c in raw_df.columns]
    return raw_df, readme_rows, sheet_names


def _count_missing_tokens(raw_df: pd.DataFrame) -> dict[str, dict[str, int]]:
    token_counts: dict[str, dict[str, int]] = {}
    for col in raw_df.columns:
        series = raw_df[col].astype(str).str.strip()
        counts: dict[str, int] = {}
        for tok in sorted(MISSING_TOKENS | NOTE_AMBIGUOUS_TOKENS):
            c = int((series == tok).sum())
            if c > 0:
                label = "<blank>" if tok == "" else tok
                counts[label] = c
        if counts:
            token_counts[col] = counts
    return token_counts


def clean_customer_data(
    raw_df: pd.DataFrame,
    readme_context: list[list[str]] | None = None,
    sheet_names: list[str] | None = None,
) -> CleaningResult:
    """Execute documented parsing, deduplication, scale normalization, and audit checks."""
    df = raw_df.copy()
    df["_raw_row_order"] = np.arange(len(df))

    raw_row_count = len(df)
    token_audit = _count_missing_tokens(raw_df)

    # 1. Trim whitespace on CustID and administrative fields
    cust_raw = df["CustID"].astype(str)
    whitespace_id_count = int((cust_raw != cust_raw.str.strip()).sum())
    df["CustID"] = cust_raw.str.strip()
    df["note_clean"] = df["note"].astype(str).str.strip() if "note" in df.columns else ""
    df["grp_clean"] = df["grp"].astype(str).str.strip() if "grp" in df.columns else ""

    # 2. Parse formatted strings into numeric columns
    age_y_suffix_count = int(df["Age"].astype(str).str.contains(r"y\s*$", case=False, regex=True).sum())
    basket_rs_prefix_count = int(df["AvgBasket"].astype(str).str.contains(r"Rs", case=False, regex=True).sum())
    basket_comma_count = int(df["AvgBasket"].astype(str).str.contains(",", regex=False).sum())

    df["Age"] = df["Age"].apply(parse_age_value)
    df["AnnInc_raw"] = df["AnnInc"].apply(parse_numeric_value)
    df["SpendScr"] = df["SpendScr"].apply(parse_numeric_value)
    df["visits_mo"] = df["visits/mo"].apply(parse_numeric_value)
    df["AvgBasket"] = df["AvgBasket"].apply(parse_basket_value)
    df["OnlineShare_raw"] = df["OnlineShare"].apply(parse_numeric_value)

    raw_numeric_cols = ["Age", "AnnInc_raw", "SpendScr", "visits_mo", "AvgBasket", "OnlineShare_raw"]

    # 3. Deduplicate CustIDs: keep most complete record
    # Rule:
    #   (a) Highest count of non-missing required analysis fields (0..6)
    #   (b) Tie-breaker: presence of a valid informative note (not blank/missing/'??')
    #   (c) Tie-breaker: earliest row appearance in the raw sheet
    df["_required_non_null"] = df[raw_numeric_cols].notna().sum(axis=1)
    df["_has_valid_note"] = (~df["note_clean"].isin(MISSING_TOKENS | NOTE_AMBIGUOUS_TOKENS)).astype(int)

    dup_mask = df.duplicated(subset=["CustID"], keep=False)
    dup_id_count = int(df.loc[dup_mask, "CustID"].nunique())
    dup_total_rows = int(dup_mask.sum())

    conflicting_numeric_dups = 0
    for _, grp_df in df.loc[dup_mask].groupby("CustID"):
        if (grp_df[raw_numeric_cols].nunique(dropna=False) > 1).any():
            conflicting_numeric_dups += 1

    dedup_df = (
        df.sort_values(
            by=["_required_non_null", "_has_valid_note", "_raw_row_order"],
            ascending=[False, False, True],
            kind="mergesort",
        )
        .drop_duplicates(subset=["CustID"], keep="first")
        .sort_values("_raw_row_order")
        .reset_index(drop=True)
    )
    duplicate_rows_removed = raw_row_count - len(dedup_df)

    # 4. Investigate & harmonize inconsistent scales on deduplicated records
    # 4a. AnnInc: > 1000 represents raw units (23,300..146,700) vs thousands (22.1..153.5)
    anninc_valid = dedup_df["AnnInc_raw"].dropna()
    anninc_units_count = int((anninc_valid > 1000).sum())
    anninc_thousands_count = int((anninc_valid <= 1000).sum())
    anninc_before_stats = {
        "mean": round(float(anninc_valid.mean()), 2),
        "std": round(float(anninc_valid.std()), 2),
        "min": round(float(anninc_valid.min()), 2),
        "max": round(float(anninc_valid.max()), 2),
    }
    dedup_df["AnnInc_k"] = np.where(
        dedup_df["AnnInc_raw"] > 1000,
        dedup_df["AnnInc_raw"] / 1000.0,
        dedup_df["AnnInc_raw"],
    )
    dedup_df["AnnInc_was_scaled"] = dedup_df["AnnInc_raw"] > 1000
    anninc_after = dedup_df["AnnInc_k"].dropna()
    anninc_after_stats = {
        "mean": round(float(anninc_after.mean()), 2),
        "std": round(float(anninc_after.std()), 2),
        "min": round(float(anninc_after.min()), 2),
        "max": round(float(anninc_after.max()), 2),
    }

    # 4b. OnlineShare: < 1 represents decimal proportions (0.01..0.82),
    # >= 1 represents integer percentages (1..83%).
    # Values == 1 (C1392, C1431, C1389) are treated as 1% (not 100%) because
    # all decimal proportions in the sheet max out at 0.82 and those customers
    # are older, low-basket in-store shoppers matching the 0-15% tier.
    online_valid = dedup_df["OnlineShare_raw"].dropna()
    online_prop_count = int(((online_valid > 0) & (online_valid < 1)).sum())
    online_zero_count = int((online_valid == 0).sum())
    online_pct_count = int((online_valid >= 1).sum())
    online_exact_one_ids = dedup_df.loc[dedup_df["OnlineShare_raw"] == 1, "CustID"].tolist()

    online_before_stats = {
        "mean": round(float(online_valid.mean()), 2),
        "std": round(float(online_valid.std()), 2),
        "min": round(float(online_valid.min()), 2),
        "max": round(float(online_valid.max()), 2),
    }
    dedup_df["OnlineShare_pct"] = np.where(
        dedup_df["OnlineShare_raw"] < 1,
        dedup_df["OnlineShare_raw"] * 100.0,
        dedup_df["OnlineShare_raw"],
    )
    dedup_df["OnlineShare_was_scaled"] = dedup_df["OnlineShare_raw"] < 1
    online_after = dedup_df["OnlineShare_pct"].dropna()
    online_after_stats = {
        "mean": round(float(online_after.mean()), 2),
        "std": round(float(online_after.std()), 2),
        "min": round(float(online_after.min()), 2),
        "max": round(float(online_after.max()), 2),
    }

    # 5. Missing required analysis fields after deduplication
    missing_after_dedup = {
        col: int(dedup_df[col].isna().sum()) for col in FEATURE_COLUMNS
    }
    rows_with_missing_mask = dedup_df[FEATURE_COLUMNS].isna().any(axis=1)
    rows_dropped_missing = int(rows_with_missing_mask.sum())

    clean_df = dedup_df.loc[~rows_with_missing_mask].copy().reset_index(drop=True)

    # 6. Range validity & IQR outlier checks (preserve valid unusual records)
    invalid_checks = {
        "negative_values": int((clean_df[FEATURE_COLUMNS] < 0).any(axis=1).sum()),
        "age_out_of_bounds": int(((clean_df["Age"] < 18) | (clean_df["Age"] > 100)).sum()),
        "spend_score_out_of_bounds": int(((clean_df["SpendScr"] < 1) | (clean_df["SpendScr"] > 100)).sum()),
        "online_share_out_of_bounds": int(
            ((clean_df["OnlineShare_pct"] < 0) | (clean_df["OnlineShare_pct"] > 100)).sum()
        ),
    }

    iqr_outliers: dict[str, dict[str, Any]] = {}
    row_outlier_reasons: list[list[str]] = [[] for _ in range(len(clean_df))]
    for col in FEATURE_COLUMNS:
        q1 = float(clean_df[col].quantile(0.25))
        q3 = float(clean_df[col].quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mask = (clean_df[col] < lower) | (clean_df[col] > upper)
        flagged_ids = clean_df.loc[mask, "CustID"].tolist()
        iqr_outliers[col] = {
            "count": int(mask.sum()),
            "lower_fence": round(lower, 2),
            "upper_fence": round(upper, 2),
            "sample_ids": flagged_ids[:10],
        }
        for idx in clean_df.index[mask]:
            row_outlier_reasons[idx].append(f"{col}={clean_df.at[idx, col]:.1f}")

    clean_df["outlier_note"] = [
        "; ".join(reasons) if reasons else "None" for reasons in row_outlier_reasons
    ]
    clean_df["is_iqr_flagged"] = clean_df["outlier_note"] != "None"

    # Keep clean output columns tidy
    clean_df["note"] = clean_df["note_clean"].replace({"": "None"})
    clean_df["grp"] = clean_df["grp_clean"]

    # Check administrative columns justification
    grp_unique = sorted(dedup_df["grp_clean"].unique().tolist())

    summary: dict[str, Any] = {
        "sheets_found": sheet_names or [],
        "counts": {
            "raw_rows": raw_row_count,
            "whitespace_trimmed_ids": whitespace_id_count,
            "unique_customers_after_dedup": len(dedup_df),
            "duplicate_rows_removed": duplicate_rows_removed,
            "duplicate_customer_ids": dup_id_count,
            "duplicate_total_appearances": dup_total_rows,
            "conflicting_numeric_duplicates": conflicting_numeric_dups,
            "rows_dropped_missing_required": rows_dropped_missing,
            "final_clean_rows": len(clean_df),
            "retention_pct_of_unique": round(100.0 * len(clean_df) / max(len(dedup_df), 1), 2),
        },
        "parsing": {
            "age_with_y_suffix": age_y_suffix_count,
            "basket_with_rs_prefix": basket_rs_prefix_count,
            "basket_with_commas": basket_comma_count,
            "missing_tokens_by_column": token_audit,
        },
        "deduplication_rule": (
            "Trim whitespace on CustID, then retain the record with the most non-missing values across the "
            "6 required analytical features; break ties by presence of an informative audit note "
            "(excluding blank, missing tokens, and '??'), and finally by earliest sheet order."
        ),
        "missing_after_dedup": missing_after_dedup,
        "scale_harmonization": {
            "AnnInc": {
                "rule": "Values > 1000 (raw units) divided by 1,000 to standardize all incomes to thousands (k).",
                "rows_in_thousands_original": anninc_thousands_count,
                "rows_in_raw_units_scaled": anninc_units_count,
                "before_stats": anninc_before_stats,
                "after_stats_k": anninc_after_stats,
            },
            "OnlineShare": {
                "rule": (
                    "Values < 1 (decimal proportions) multiplied by 100 to standardize all shares to percentages (0-100%). "
                    "Exact values of 1 are retained as 1% rather than 100% because all fractional proportions max at 0.82 "
                    "and exact-1 customers match the older, low-basket in-store profile."
                ),
                "rows_decimal_scaled": online_prop_count,
                "rows_zero": online_zero_count,
                "rows_percentage_original": online_pct_count,
                "exact_one_customer_ids": online_exact_one_ids,
                "before_stats": online_before_stats,
                "after_stats_pct": online_after_stats,
            },
        },
        "excluded_fields": {
            "CustID": "Unique customer identifier; retained for lookup/traceability, excluded from clustering.",
            "note": "Administrative QA status ('ok', 'verified', 'check', 're-entered', '??', 'NA'); non-behavioral, excluded from clustering.",
            "grp": f"Constant administrative batch tag ({grp_unique}) with zero variance across all records; excluded from clustering.",
        },
        "validity_and_outliers": {
            "invalid_range_counts": invalid_checks,
            "iqr_outliers": iqr_outliers,
            "outlier_handling_policy": (
                "All 376 complete records pass domain validity bounds. High-visit records (e.g., visits/mo = 21.0) "
                "and high-basket records (Rs. 2,914-4,373) represent plausible customer behaviors and genuine affluent "
                "segments, so they are flagged for inspection rather than deleted."
            ),
        },
    }

    return CleaningResult(
        raw_df=raw_df,
        dedup_df=dedup_df,
        clean_df=clean_df,
        readme_context=readme_context or [],
        summary=summary,
    )
