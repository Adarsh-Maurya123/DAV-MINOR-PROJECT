# Data Dictionary — *Who's Really Shopping?*

This dictionary documents the raw workbook fields (`07_Whos_Really_Shopping.xlsx`), the cleaned analytical dataset, and the derived segmentation/PCA outputs produced by `src/cleaning.py` and `src/analysis.py`.

## 1. Raw Workbook (`Data` Sheet — 472 Rows)

| Raw Column | Description | Observed Raw Formats / Issues | Handling in Cleaning Pipeline |
| :--- | :--- | :--- | :--- |
| `CustID` | Customer loyalty identifier | Strings like `C1313`; 4 rows had trailing whitespace (`C1162 `, `C1073 `, `C1248 `, `C1403 `); 20 IDs repeated (42 duplicate rows) | Trimmed whitespace; deduplicated keeping the most complete record (472 -> 450 unique customers); excluded from clustering |
| `Age` | Customer age in years | Integers (`40`) and suffixed strings (`44 y`, 115 rows) | Stripped `y` suffix and parsed to float (`18.0`–`76.0`); retained for clustering |
| `AnnInc` | Annual income | Mixed scales: 344 deduplicated rows in thousands (`22.1`–`153.5`) and 84 rows in raw currency units (`23300`–`146700`); missing tokens (`N/A`, `?`, `-`, `null`, blank) | Values `> 1000` divided by `1,000` to standardize to `AnnInc_k` (thousands); missing rows dropped after dedup |
| `SpendScr` | Mall spending score (`1–100`) | Numeric (`5`–`100`) plus missing tokens (`-`, `?`, `N/A`, `null`, blank) | Parsed to float; missing rows dropped after dedup; retained for clustering |
| `visits/mo` | Mall visits per month | Numeric (`0.5`–`21.0`) plus missing tokens (`N/A`, `-`, `?`, `null`, blank) | Renamed to `visits_mo`; missing rows dropped after dedup; two `21.0` records flagged via IQR but retained |
| `AvgBasket` | Average purchase basket (Rs.) | Plain integers (`1241`), `"Rs."` prefixes (`Rs.683`, 140 rows), and comma separators (`"Rs.3,242"`, 69 rows) | Stripped `Rs.` and commas, parsed to float (`471.0`–`4373.0`); retained for clustering |
| `OnlineShare` | Share of online purchases | Mixed scales: 263 deduplicated decimal proportions (`0.01`–`0.82`), 177 percentage values (`1`–`83`), and 10 zeros (`0`) | Values `< 1` multiplied by `100` to standardize to `OnlineShare_pct` (`0.0`–`83.0%`); exact `1` values (`C1392`, `C1431`, `C1389`) kept as `1%` |
| `note` | Free-text data-entry QA tag | `ok`, `verified`, `check`, `re-entered`, `??`, `NA`, blank | Used only as secondary tie-breaker during deduplication; excluded from clustering |
| `grp` | Batch / cohort tag | Constant `"B-07"` across all 472 rows | Zero variance; excluded from clustering |

## 2. Cleaned & Derived Analytical Columns (`376` Complete Records)

| Column | Type | Unit / Range | Description |
| :--- | :--- | :--- | :--- |
| `CustID` | `str` | `C1000`–`C1449` | Trimmed unique loyalty customer ID |
| `Age` | `float` | Years (`18`–`76`) | Cleaned customer age |
| `AnnInc_k` | `float` | Thousands (`22.1`–`153.5`) | Harmonized annual income in thousands |
| `SpendScr` | `float` | Index (`5`–`100`) | Mall spending score |
| `visits_mo` | `float` | Visits/month (`0.5`–`21.0`) | Monthly mall visit frequency |
| `AvgBasket` | `float` | Indian Rupees (`471`–`4373`) | Average transaction basket size |
| `OnlineShare_pct` | `float` | Percentage (`0`–`83%`) | Harmonized share of online purchases |
| `AnnInc_was_scaled` | `bool` | `True` / `False` | Indicates whether `AnnInc` was divided by `1,000` |
| `OnlineShare_was_scaled` | `bool` | `True` / `False` | Indicates whether `OnlineShare` was multiplied by `100` |
| `is_iqr_flagged` | `bool` | `True` / `False` | `True` if any feature falls outside `1.5 * IQR` fences (flagged, not removed) |
| `outlier_note` | `str` | Text | Lists IQR-flagged feature values for the customer, or `"None"` |
| `cluster_id` | `int` | `1`–`k` | Assigned K-means cluster identifier (default `k = 5`) |
| `cluster_name` | `str` | Text | Descriptive marketing segment name derived from cluster centroids |
| `cluster_label` | `str` | Text | Combined ID and segment name (e.g., `C1: Affluent High Spenders`) |
| `PC1`, `PC2` | `float` | Standardized PC scores | First two Principal Component coordinates (`80.93%` combined variance explained) |

## 3. Missing-Value Tokens Recognized

`""` (blank), `"N/A"`, `"NA"`, `"n/a"`, `"na"`, `"null"`, `"NULL"`, `"?"`, `"-"`, `"None"`, `"none"`, `"nan"`, `"NaN"`.  
In `note`, `"??"` is treated as an unverified QA indicator rather than an informative audit status during deduplication tie-breaking.
