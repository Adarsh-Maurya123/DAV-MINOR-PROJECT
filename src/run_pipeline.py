"""Reproducible CLI entry point to run cleaning, clustering, PCA, and export artifacts."""

from __future__ import annotations

import json
from pathlib import Path

from src.analysis import run_customer_analysis
from src.cleaning import clean_customer_data, load_workbook_sheets
from src.config import (
    CLEANED_DATA_PATH,
    DEFAULT_K,
    DEFAULT_WORKBOOK_PATH,
    FEATURE_COLUMNS,
    PROCESSED_DIR,
    SEGMENTED_DATA_PATH,
    SUMMARY_JSON_PATH,
)


def run_full_pipeline(
    workbook_path: Path = DEFAULT_WORKBOOK_PATH,
    selected_k: int = DEFAULT_K,
    save_outputs: bool = True,
):
    """Load the raw Excel workbook, clean data, run analysis, and optionally persist processed files."""
    raw_df, readme_context, sheet_names = load_workbook_sheets(workbook_path)
    cleaning_result = clean_customer_data(raw_df, readme_context=readme_context, sheet_names=sheet_names)
    analysis_result = run_customer_analysis(cleaning_result.clean_df, selected_k=selected_k)

    if save_outputs:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        clean_export_cols = [
            "CustID",
            *FEATURE_COLUMNS,
            "AnnInc_was_scaled",
            "OnlineShare_was_scaled",
            "is_iqr_flagged",
            "outlier_note",
            "note",
            "grp",
        ]
        cleaning_result.clean_df[clean_export_cols].to_csv(CLEANED_DATA_PATH, index=False)
        analysis_result.segmented_df[
            clean_export_cols + ["cluster_id", "cluster_name", "cluster_label", "PC1", "PC2"]
        ].to_csv(SEGMENTED_DATA_PATH, index=False)

        payload = {
            "data_quality": cleaning_result.summary,
            "k_metrics": analysis_result.k_metrics_df.to_dict(orient="records"),
            "k_selection_rationale": analysis_result.k_selection_rationale,
            "cluster_profiles": analysis_result.cluster_profiles_df.to_dict(orient="records"),
            "pca_variance_ratio": analysis_result.pca_variance_ratio,
            "pca_loadings": analysis_result.pca_loadings_df.to_dict(),
            "correlations": analysis_result.correlation_df.to_dict(),
        }
        SUMMARY_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return cleaning_result, analysis_result


if __name__ == "__main__":
    clean_res, ana_res = run_full_pipeline(save_outputs=True)
    print("Pipeline completed successfully.")
    print("Data quality counts:", clean_res.summary["counts"])
    print("PCA variance ratio:", ana_res.pca_variance_ratio)
    print("\nCluster profiles:")
    print(ana_res.cluster_profiles_df.to_string(index=False))
