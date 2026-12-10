"""Interactive Streamlit dashboard for the Who's Really Shopping customer segmentation project."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.analysis import run_customer_analysis
from src.cleaning import clean_customer_data, load_workbook_sheets
from src.config import DEFAULT_K, DEFAULT_WORKBOOK_PATH, FEATURE_COLUMNS, FEATURE_LABELS

st.set_page_config(
    page_title="Who's Really Shopping? — Customer Segmentation Dashboard",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

PALETTE = [
    "#2563eb",
    "#f59e0b",
    "#10b981",
    "#8b5cf6",
    "#ef4444",
    "#06b6d4",
    "#ec4899",
    "#84cc16",
]

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    .callout-note {
        background: rgba(37, 99, 235, 0.12);
        border-left: 4px solid #3b82f6;
        padding: 0.85rem 1rem;
        border-radius: 0 8px 8px 0;
        margin: 0.6rem 0 1rem 0;
        font-size: 0.94rem;
        color: inherit;
    }
    [data-testid="stMetricValue"] {
        font-size: clamp(1.25rem, 2vw, 1.75rem);
    }
    [data-testid="stMetricLabel"] p {
        font-size: 0.84rem;
        white-space: normal;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _load_workbook_bytes_from_secrets() -> bytes | None:
    """Safely read and decode base64-encoded workbook bytes from Streamlit secrets, if configured."""
    try:
        encoded = st.secrets.get("WORKBOOK_B64")
    except Exception:
        return None
    if not encoded:
        return None
    cleaned_b64 = "".join(str(encoded).split())
    return base64.b64decode(cleaned_b64)


@st.cache_data(show_spinner="Cleaning dataset and running clustering + PCA...")
def compute_pipeline(
    file_bytes: bytes | None,
    local_path_str: str | None,
    selected_k: int,
    bytes_source_label: str = "Uploaded Excel workbook",
):
    """Load workbook from uploaded/secret bytes or local path, clean data, and run analysis."""
    if file_bytes is not None:
        raw_df, readme_context, sheet_names = load_workbook_sheets(io.BytesIO(file_bytes))
        source_label = bytes_source_label
    elif local_path_str:
        path = Path(local_path_str)
        raw_df, readme_context, sheet_names = load_workbook_sheets(path)
        source_label = str(path)
    else:
        return None, None, None

    cleaning_result = clean_customer_data(raw_df, readme_context=readme_context, sheet_names=sheet_names)
    analysis_result = run_customer_analysis(cleaning_result.clean_df, selected_k=selected_k)
    return cleaning_result, analysis_result, source_label


def main():
    st.title("🛍️ Who's Really Shopping? — Customer Segmentation Dashboard")
    st.caption(
        "Reproducible data cleaning, K-means segmentation, PCA mapping, and correlation analysis "
        "for mall loyalty-card customers."
    )

    # Sidebar: Data source & interactive controls
    with st.sidebar:
        st.header("Data Source & Controls")
        uploaded_file = st.file_uploader(
            "Upload Excel Workbook (.xlsx)",
            type=["xlsx"],
            help="Upload 07_Whos_Really_Shopping.xlsx or another workbook with the same Data schema.",
        )

        default_exists = DEFAULT_WORKBOOK_PATH.exists()
        custom_path = st.text_input(
            "Or local workbook path",
            value=str(DEFAULT_WORKBOOK_PATH) if default_exists else "",
            placeholder="data/raw/07_Whos_Really_Shopping.xlsx",
            help="Used automatically when no file is uploaded and the file exists locally.",
        )

        selected_k = st.slider(
            "Number of Clusters (k)",
            min_value=3,
            max_value=8,
            value=DEFAULT_K,
            step=1,
            help="Default k=5 is supported by the elbow inflection and balanced cluster sizes.",
        )

    file_bytes = uploaded_file.getvalue() if uploaded_file is not None else None
    bytes_source_label = "Uploaded Excel workbook"
    valid_local_path = custom_path.strip() if custom_path.strip() and Path(custom_path.strip()).exists() else None

    if file_bytes is None and valid_local_path is None:
        secret_bytes = _load_workbook_bytes_from_secrets()
        if secret_bytes is not None:
            file_bytes = secret_bytes
            bytes_source_label = "Streamlit Cloud Secrets (WORKBOOK_B64)"

    if file_bytes is None and valid_local_path is None:
        st.info(
            "No local workbook found at `data/raw/07_Whos_Really_Shopping.xlsx` and no `WORKBOOK_B64` secret configured. "
            "Please upload `07_Whos_Really_Shopping.xlsx` in the sidebar to generate the interactive analysis."
        )
        st.stop()

    try:
        clean_res, ana_res, source_label = compute_pipeline(
            file_bytes,
            valid_local_path,
            selected_k,
            bytes_source_label=bytes_source_label,
        )
    except Exception as exc:
        st.error(f"Could not process the workbook: {exc}")
        st.stop()

    summary = clean_res.summary
    counts = summary["counts"]
    seg_df = ana_res.segmented_df.copy()
    profiles_df = ana_res.cluster_profiles_df.copy()
    k_metrics_df = ana_res.k_metrics_df.copy()

    # Sidebar filters after clusters exist
    all_cluster_labels = sorted(seg_df["cluster_label"].unique().tolist())
    with st.sidebar:
        st.divider()
        st.subheader("Filter Customers")
        selected_clusters = st.multiselect(
            "Clusters",
            options=all_cluster_labels,
            default=all_cluster_labels,
        )
        cust_query = st.text_input(
            "Search Customer ID",
            value="",
            placeholder="e.g. C1143 or C1379",
        ).strip()
        only_outliers = st.checkbox("Only show IQR-flagged customers", value=False)
        st.divider()
        st.caption(f"**Active source:** `{source_label}`")

    # Apply filters
    filtered_df = seg_df[seg_df["cluster_label"].isin(selected_clusters)].copy()
    if cust_query:
        filtered_df = filtered_df[
            filtered_df["CustID"].str.contains(cust_query, case=False, na=False)
        ]
    if only_outliers:
        filtered_df = filtered_df[filtered_df["is_iqr_flagged"]]

    # Project introduction
    with st.expander("About This Project & Dataset Context", expanded=False):
        st.markdown(
            "A retail mall collected loyalty-card records for **450 unique customers** "
            "(**472 raw rows** including repeats) with inconsistent formatting (`44 y`, `Rs.3,242`), "
            "mixed income and online-share scales, and missing-value tokens (`N/A`, `null`, `?`, `-`). "
            "All metrics, charts, and segment profiles on this page are computed live from the unified "
            "`src/cleaning.py` and `src/analysis.py` pipeline."
        )
        if clean_res.readme_context:
            readme_preview = "\n".join(" — ".join(r) for r in clean_res.readme_context[:7])
            st.text(readme_preview)

    # Top KPI summary strip
    active_k_row = k_metrics_df.loc[k_metrics_df["k"] == selected_k].iloc[0]
    total_pca_var = sum(ana_res.pca_variance_ratio) * 100.0

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Raw Rows", f"{counts['raw_rows']:,}")
    k2.metric("Unique IDs", f"{counts['unique_customers_after_dedup']:,}", f"-{counts['duplicate_rows_removed']} dupes")
    k3.metric("Clean Rows", f"{counts['final_clean_rows']:,}", f"{counts['retention_pct_of_unique']}% kept")
    k4.metric("Filtered", f"{len(filtered_df):,}", f"k = {selected_k}")
    k5.metric(f"Silhouette (k={selected_k})", f"{active_k_row['silhouette']:.3f}")
    k6.metric("PCA 2D Var", f"{total_pca_var:.1f}%")

    # Main interactive tabs
    tab_overview, tab_diagnostics, tab_corr, tab_table, tab_quality = st.tabs(
        [
            "📍 PCA Map & Segment Profiles",
            "📈 Elbow & Silhouette",
            "🔗 Correlation Heatmap",
            "🔎 Customer Explorer",
            "🧹 Data Quality & Assumptions",
        ]
    )

    # --- TAB 1: PCA Scatter & Cluster Profiles ---
    with tab_overview:
        col_pca, col_sizes = st.columns([1.65, 1.0], gap="large")

        with col_pca:
            st.subheader("2D PCA Customer Map")
            v1, v2 = [round(v * 100, 1) for v in ana_res.pca_variance_ratio]
            color_map = {
                lbl: PALETTE[i % len(PALETTE)] for i, lbl in enumerate(all_cluster_labels)
            }

            if filtered_df.empty:
                st.warning("No customers match the current filter/search selection.")
            else:
                fig_pca = px.scatter(
                    filtered_df,
                    x="PC1",
                    y="PC2",
                    color="cluster_label",
                    color_discrete_map=color_map,
                    category_orders={"cluster_label": all_cluster_labels},
                    custom_data=[
                        "CustID",
                        "cluster_name",
                        "Age",
                        "AnnInc_k",
                        "SpendScr",
                        "visits_mo",
                        "AvgBasket",
                        "OnlineShare_pct",
                        "outlier_note",
                    ],
                    labels={
                        "PC1": f"PC1 ({v1}% variance — Digital Engagement vs. Age)",
                        "PC2": f"PC2 ({v2}% variance — Income & Basket Size)",
                        "cluster_label": "Customer Segment",
                    },
                    height=470,
                )
                fig_pca.update_traces(
                    marker=dict(size=9, opacity=0.88, line=dict(width=0.7, color="white")),
                    hovertemplate=(
                        "<b>%{customdata[0]}</b> — %{customdata[1]}<br>"
                        "Age: %{customdata[2]:.0f} yrs<br>"
                        "Annual Income: %{customdata[3]:.1f}k<br>"
                        "Spending Score: %{customdata[4]:.0f} / 100<br>"
                        "Visits / Month: %{customdata[5]:.1f}<br>"
                        "Avg Basket: Rs. %{customdata[6]:,.0f}<br>"
                        "Online Share: %{customdata[7]:.0f}%<br>"
                        "IQR Flag: %{customdata[8]}<extra></extra>"
                    ),
                )
                if cust_query:
                    fig_pca.add_trace(
                        go.Scatter(
                            x=filtered_df["PC1"],
                            y=filtered_df["PC2"],
                            mode="markers",
                            marker=dict(
                                size=16,
                                symbol="circle-open",
                                color="#0f172a",
                                line=dict(width=2.5),
                            ),
                            name=f"Match: '{cust_query}'",
                            hoverinfo="skip",
                        )
                    )
                fig_pca.update_layout(
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                    margin=dict(l=10, r=10, t=35, b=10),
                )
                st.plotly_chart(fig_pca, width="stretch")

        with col_sizes:
            st.subheader("Cluster Size Share")
            fig_size = px.bar(
                profiles_df,
                x="Customers",
                y="Label",
                orientation="h",
                color="Label",
                color_discrete_map=color_map,
                text=profiles_df.apply(lambda r: f"{int(r['Customers'])} ({r['Share (%)']:.1f}%)", axis=1),
                height=470,
            )
            fig_size.update_traces(textposition="outside", cliponaxis=False)
            fig_size.update_layout(
                showlegend=False,
                yaxis=dict(title="", categoryorder="total ascending", automargin=True),
                xaxis=dict(title="Customer Count", range=[0, profiles_df["Customers"].max() * 1.38]),
                margin=dict(l=10, r=36, t=35, b=10),
            )
            st.plotly_chart(fig_size, width="stretch")

        st.subheader("Cluster Profile Comparison (Standardized Feature Means)")
        # Compare cluster means normalized as Z-scores relative to cleaned dataset
        z_rows = []
        overall_mean = seg_df[FEATURE_COLUMNS].mean()
        overall_std = seg_df[FEATURE_COLUMNS].std()
        for _, prow in profiles_df.iterrows():
            for col in FEATURE_COLUMNS:
                z_val = (prow[f"Mean {col}"] - overall_mean[col]) / overall_std[col]
                z_rows.append(
                    {
                        "Segment": prow["Label"],
                        "Feature": FEATURE_LABELS[col],
                        "Z-Score vs. Overall Mean": round(float(z_val), 2),
                        "Actual Mean": prow[f"Mean {col}"],
                    }
                )
        z_df = pd.DataFrame(z_rows)
        fig_prof = px.bar(
            z_df,
            x="Feature",
            y="Z-Score vs. Overall Mean",
            color="Segment",
            barmode="group",
            color_discrete_map=color_map,
            hover_data={"Actual Mean": ":.2f"},
            height=380,
        )
        fig_prof.add_hline(y=0, line_dash="dash", line_color="#64748b")
        fig_prof.update_layout(
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            margin=dict(l=10, r=10, t=35, b=10),
        )
        st.plotly_chart(fig_prof, width="stretch")

        st.subheader("Segment Summary Table")
        display_profile_cols = [
            "Label",
            "Customers",
            "Share (%)",
            "Mean Age",
            "Mean AnnInc_k",
            "Mean SpendScr",
            "Mean visits_mo",
            "Mean AvgBasket",
            "Mean OnlineShare_pct",
        ]
        st.dataframe(
            profiles_df[display_profile_cols].rename(
                columns={
                    "Label": "Cluster Segment",
                    "Mean Age": "Avg Age (yrs)",
                    "Mean AnnInc_k": "Avg Income (k)",
                    "Mean SpendScr": "Avg Spend Score",
                    "Mean visits_mo": "Avg Visits/mo",
                    "Mean AvgBasket": "Avg Basket (Rs.)",
                    "Mean OnlineShare_pct": "Avg Online (%)",
                }
            ),
            width="stretch",
            hide_index=True,
        )

        with st.expander("PCA Loadings (How PC1 & PC2 Combine the 6 Features)"):
            st.dataframe(
                ana_res.pca_loadings_df.rename(index=FEATURE_LABELS),
                width="stretch",
            )

    # --- TAB 2: Elbow & Silhouette Diagnostics ---
    with tab_diagnostics:
        st.subheader("Evaluating Cluster Counts (k = 2 to 10)")
        st.markdown(
            f"<div class='callout-note'><strong>Cluster Selection Rationale:</strong> "
            f"{ana_res.k_selection_rationale['explanation']}</div>",
            unsafe_allow_html=True,
        )

        c1, c2 = st.columns(2, gap="large")
        with c1:
            fig_elbow = px.line(
                k_metrics_df,
                x="k",
                y="inertia",
                markers=True,
                title="Elbow Curve (Within-Cluster Inertia vs. k)",
                labels={"k": "Number of Clusters (k)", "inertia": "Inertia (WCSS)"},
                height=390,
            )
            fig_elbow.update_traces(line=dict(color="#2563eb", width=3), marker=dict(size=9))
            fig_elbow.add_vline(
                x=selected_k,
                line_dash="dash",
                line_color="#dc2626",
                annotation_text=f"Active k={selected_k}",
                annotation_position="top right",
            )
            st.plotly_chart(fig_elbow, width="stretch")

        with c2:
            fig_sil = px.line(
                k_metrics_df,
                x="k",
                y="silhouette",
                markers=True,
                title="Silhouette Score vs. k (Higher = Better Separation)",
                labels={"k": "Number of Clusters (k)", "silhouette": "Mean Silhouette Score"},
                height=390,
            )
            fig_sil.update_traces(line=dict(color="#059669", width=3), marker=dict(size=9))
            fig_sil.add_vline(
                x=selected_k,
                line_dash="dash",
                line_color="#dc2626",
                annotation_text=f"Active k={selected_k}",
                annotation_position="bottom left",
            )
            st.plotly_chart(fig_sil, width="stretch")

        st.subheader("Full K-Means Evaluation Metrics")
        st.dataframe(
            k_metrics_df.rename(
                columns={
                    "k": "k",
                    "inertia": "Inertia (WCSS)",
                    "silhouette": "Silhouette Score",
                    "calinski_harabasz": "Calinski-Harabasz",
                    "davies_bouldin": "Davies-Bouldin (lower=better)",
                    "min_cluster_size": "Min Cluster Size",
                    "max_cluster_size": "Max Cluster Size",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    # --- TAB 3: Correlation Heatmap ---
    with tab_corr:
        st.subheader("Feature Correlation Heatmap (Pearson r)")
        st.markdown(
            "<div class='callout-note'><strong>Important Statistical Caveat:</strong> "
            "Correlation measures linear association within this observational cross-sectional sample "
            "and <strong>does not establish cause and effect</strong>. For example, higher online share "
            "co-occurs with higher spending score and younger age in this cohort, but promoting online "
            "channels does not by itself cause higher spending.</div>",
            unsafe_allow_html=True,
        )
        corr_labeled = ana_res.correlation_df.rename(index=FEATURE_LABELS, columns=FEATURE_LABELS)
        fig_corr = px.imshow(
            corr_labeled,
            text_auto=".2f",
            zmin=-1,
            zmax=1,
            color_continuous_scale="RdBu_r",
            aspect="auto",
            height=500,
        )
        fig_corr.update_layout(margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_corr, width="stretch")

    # --- TAB 4: Searchable Customer Table ---
    with tab_table:
        st.subheader(f"Filtered Customer Records ({len(filtered_df)} of {len(seg_df)})")
        table_cols = [
            "CustID",
            "cluster_label",
            "Age",
            "AnnInc_k",
            "SpendScr",
            "visits_mo",
            "AvgBasket",
            "OnlineShare_pct",
            "is_iqr_flagged",
            "outlier_note",
            "note",
        ]
        pretty_table = filtered_df[table_cols].rename(
            columns={
                "cluster_label": "Cluster",
                "Age": "Age (yrs)",
                "AnnInc_k": "Annual Income (k)",
                "SpendScr": "Spend Score",
                "visits_mo": "Visits/mo",
                "AvgBasket": "Avg Basket (Rs.)",
                "OnlineShare_pct": "Online Share (%)",
                "is_iqr_flagged": "IQR Flagged",
                "outlier_note": "IQR Details",
                "note": "Audit Note",
            }
        )
        st.dataframe(
            pretty_table,
            width="stretch",
            hide_index=True,
            column_config={
                "Age (yrs)": st.column_config.NumberColumn(format="%d"),
                "Annual Income (k)": st.column_config.NumberColumn(format="%.1f k"),
                "Spend Score": st.column_config.NumberColumn(format="%d"),
                "Visits/mo": st.column_config.NumberColumn(format="%.1f"),
                "Avg Basket (Rs.)": st.column_config.NumberColumn(format="Rs. %,d"),
                "Online Share (%)": st.column_config.NumberColumn(format="%.0f%%"),
            },
        )
        csv_bytes = filtered_df[table_cols].to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Filtered Customer Table (CSV)",
            data=csv_bytes,
            file_name="filtered_customer_segments.csv",
            mime="text/csv",
        )

    # --- TAB 5: Data Quality & Cleaning Assumptions ---
    with tab_quality:
        st.subheader("Data-Quality Funnel & Cleaning Audit")
        q1, q2 = st.columns(2, gap="large")

        with q1:
            funnel_df = pd.DataFrame(
                [
                    {"Stage": "1. Raw rows in Data sheet", "Rows": counts["raw_rows"], "Notes": "Source preserved unchanged"},
                    {"Stage": "2. Unique customers after deduplication", "Rows": counts["unique_customers_after_dedup"], "Notes": f"Trimmed {counts['whitespace_trimmed_ids']} IDs; removed {counts['duplicate_rows_removed']} duplicate rows across {counts['duplicate_customer_ids']} IDs"},
                    {"Stage": "3. Complete records for clustering", "Rows": counts["final_clean_rows"], "Notes": f"Dropped {counts['rows_dropped_missing_required']} rows missing required analytical fields ({counts['retention_pct_of_unique']}% retained)"},
                ]
            )
            st.dataframe(funnel_df, width="stretch", hide_index=True)

            st.markdown("**Deduplication Rule**")
            st.write(summary["deduplication_rule"])

            st.markdown("**Parsing & Missing-Token Summary (Raw Sheet)**")
            parsing = summary["parsing"]
            st.write(
                f"- `Age` strings with `'y'` suffix parsed: **{parsing['age_with_y_suffix']}**\n"
                f"- `AvgBasket` strings with `'Rs.'` prefix parsed: **{parsing['basket_with_rs_prefix']}** "
                f"(**{parsing['basket_with_commas']}** with comma separators)"
            )
            missing_dedup_df = pd.DataFrame(
                [{"Feature": FEATURE_LABELS[k], "Missing (of 450 unique)": v} for k, v in summary["missing_after_dedup"].items()]
            )
            st.dataframe(missing_dedup_df, width="stretch", hide_index=True)

        with q2:
            st.markdown("**Scale Harmonization Assumptions & Impact**")
            ann = summary["scale_harmonization"]["AnnInc"]
            onl = summary["scale_harmonization"]["OnlineShare"]
            scale_df = pd.DataFrame(
                [
                    {
                        "Variable": "AnnInc -> AnnInc_k",
                        "Rows Scaled": f"{ann['rows_in_raw_units_scaled']} / {ann['rows_in_thousands_original'] + ann['rows_in_raw_units_scaled']}",
                        "Before Mean (Range)": f"{ann['before_stats']['mean']:,.1f} ({ann['before_stats']['min']}–{ann['before_stats']['max']:,.0f})",
                        "After Mean (Range)": f"{ann['after_stats_k']['mean']:.2f}k ({ann['after_stats_k']['min']}k–{ann['after_stats_k']['max']}k)",
                    },
                    {
                        "Variable": "OnlineShare -> OnlineShare_pct",
                        "Rows Scaled": f"{onl['rows_decimal_scaled']} decimals -> %",
                        "Before Mean (Range)": f"{onl['before_stats']['mean']:.2f} ({onl['before_stats']['min']}–{onl['before_stats']['max']})",
                        "After Mean (Range)": f"{onl['after_stats_pct']['mean']:.2f}% ({onl['after_stats_pct']['min']}%–{onl['after_stats_pct']['max']}%)",
                    },
                ]
            )
            st.dataframe(scale_df, width="stretch", hide_index=True)
            st.caption(f"**AnnInc rule:** {ann['rule']}")
            st.caption(
                f"**OnlineShare rule:** {onl['rule']} "
                f"(Exact `1` IDs treated as 1%: {', '.join(onl['exact_one_customer_ids']) or 'None'})"
            )

            st.markdown("**Excluded Administrative Columns**")
            for field, reason in summary["excluded_fields"].items():
                st.write(f"- `{field}`: {reason}")

            st.markdown("**Outlier & Domain Validity Policy**")
            st.write(summary["validity_and_outliers"]["outlier_handling_policy"])
            iqr_rows = [
                {
                    "Feature": FEATURE_LABELS[col],
                    "IQR Flagged Count": info["count"],
                    "1.5*IQR Fences": f"[{info['lower_fence']}, {info['upper_fence']}]",
                    "Sample IDs": ", ".join(info["sample_ids"][:5]) or "None",
                }
                for col, info in summary["validity_and_outliers"]["iqr_outliers"].items()
            ]
            st.dataframe(pd.DataFrame(iqr_rows), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
