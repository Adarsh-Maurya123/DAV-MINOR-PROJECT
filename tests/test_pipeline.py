"""Unit and integration tests for data cleaning and customer segmentation analysis."""

from pathlib import Path
import pandas as pd
import pytest

from src.analysis import run_customer_analysis
from src.cleaning import (
    clean_customer_data,
    load_workbook_sheets,
    parse_age_value,
    parse_basket_value,
    parse_numeric_value,
)
from src.config import DEFAULT_WORKBOOK_PATH, FEATURE_COLUMNS


def test_parsers_handle_formats_and_missing_tokens():
    assert parse_age_value("44 y") == 44.0
    assert parse_age_value("69") == 69.0
    assert pd.isna(parse_age_value("N/A"))

    assert parse_basket_value("Rs.3,242") == 3242.0
    assert parse_basket_value("Rs.683") == 683.0
    assert parse_basket_value("1241") == 1241.0
    assert pd.isna(parse_basket_value("-"))

    for tok in ["N/A", "NA", "null", "?", "-", ""]:
        assert pd.isna(parse_numeric_value(tok))


def test_deduplication_prefers_most_complete_and_valid_note():
    sample = pd.DataFrame(
        [
            {
                "CustID": "C9001 ",
                "Age": "35 y",
                "AnnInc": "N/A",
                "SpendScr": "50",
                "visits/mo": "4",
                "AvgBasket": "Rs.1,200",
                "OnlineShare": "0.4",
                "note": "ok",
                "grp": "B-07",
            },
            {
                "CustID": "C9001",
                "Age": "35 y",
                "AnnInc": "60.5",
                "SpendScr": "50",
                "visits/mo": "4",
                "AvgBasket": "Rs.1,200",
                "OnlineShare": "0.4",
                "note": "??",
                "grp": "B-07",
            },
            {
                "CustID": "C9002",
                "Age": "68",
                "AnnInc": "33600",
                "SpendScr": "24",
                "visits/mo": "2.7",
                "AvgBasket": "891",
                "OnlineShare": "1",
                "note": "check",
                "grp": "B-07",
            },
        ]
    )
    res = clean_customer_data(sample)
    assert res.summary["counts"]["unique_customers_after_dedup"] == 2
    assert res.summary["counts"]["final_clean_rows"] == 2

    c9001 = res.clean_df.loc[res.clean_df["CustID"] == "C9001"].iloc[0]
    assert c9001["AnnInc_k"] == pytest.approx(60.5)
    assert c9001["OnlineShare_pct"] == pytest.approx(40.0)

    c9002 = res.clean_df.loc[res.clean_df["CustID"] == "C9002"].iloc[0]
    assert c9002["AnnInc_k"] == pytest.approx(33.6)
    # Exact 1 is preserved as 1%, not 100%
    assert c9002["OnlineShare_pct"] == pytest.approx(1.0)


@pytest.mark.skipif(not Path(DEFAULT_WORKBOOK_PATH).exists(), reason="Local raw workbook not present")
def test_full_workbook_pipeline_counts_and_clusters():
    raw_df, readme_context, sheet_names = load_workbook_sheets(DEFAULT_WORKBOOK_PATH)
    clean_res = clean_customer_data(raw_df, readme_context=readme_context, sheet_names=sheet_names)

    counts = clean_res.summary["counts"]
    assert counts["raw_rows"] == 472
    assert counts["unique_customers_after_dedup"] == 450
    assert counts["duplicate_rows_removed"] == 22
    assert counts["final_clean_rows"] == 376
    assert clean_res.clean_df[FEATURE_COLUMNS].isna().sum().sum() == 0

    # Unusual high-visit records are preserved, not deleted
    assert set(["C1379", "C1193"]).issubset(set(clean_res.clean_df["CustID"]))

    ana_res = run_customer_analysis(clean_res.clean_df, selected_k=5)
    assert len(ana_res.cluster_profiles_df) == 5
    assert ana_res.cluster_profiles_df["Customers"].sum() == 376
    k5_sil = ana_res.k_metrics_df.loc[ana_res.k_metrics_df["k"] == 5, "silhouette"].iloc[0]
    assert k5_sil > 0.60
    assert sum(ana_res.pca_variance_ratio) > 0.75
