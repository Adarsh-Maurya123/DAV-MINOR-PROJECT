# Mini-Project Report: Customer Segmentation Analysis (*Who's Really Shopping?*)

## 1. Objective

The objective of this project is to uncover natural, actionable customer segments from raw mall loyalty-card records (`07_Whos_Really_Shopping.xlsx`) so marketing teams can tailor retention, basket-growth, and omnichannel campaigns. Because the raw dataset contains inconsistent formatting, duplicate customer entries, mixed measurement scales, and missing values, a secondary objective is to establish a fully reproducible data-cleaning and quality-auditing pipeline before clustering.

---

## 2. Data Preparation & Quality Summary

The raw workbook contains two sheets: `README` (dataset context and column descriptions) and `Data` (**472 raw rows** across 9 columns). The source workbook is preserved completely untouched; all transformations occur programmatically in `src/cleaning.py`.

### 2.1 Parsing & Missing-Value Normalization
- **Whitespace trimming:** 4 `CustID` entries had trailing spaces (`C1162 `, `C1073 `, `C1248 `, `C1403 `), which prevented naive exact-match deduplication until trimmed.
- **Formatted text parsing:** 115 `Age` entries included a `" y"` suffix (e.g., `44 y`), 140 `AvgBasket` entries included an `"Rs."` prefix, and 69 `AvgBasket` entries included comma separators (e.g., `Rs.3,242`). All were parsed into clean numeric values.
- **Missing-value tokens:** Standardized `""` (blank), `N/A`, `NA`, `null`, `?`, and `-` across analytical columns (`AnnInc`: 23 raw missing tokens; `SpendScr`: 32; `visits/mo`: 31).

### 2.2 Deduplication Rule
- **Finding:** After trimming `CustID`, the 472 raw rows collapse to **450 unique customers**. Exactly **20 customer IDs** appear multiple times (42 total appearances, 22 excess rows removed). None of the duplicate pairs conflict on any numeric behavioral field; they differ only in trailing ID whitespace or the administrative `note` column.
- **Rule applied:** Retain the row with the highest count of non-missing required analytical features (0–6); break ties by presence of an informative audit `note` (excluding blank, missing tokens, and `??`), and finally by earliest sheet row order.

### 2.3 Scale Investigation & Harmonization
Two variables exhibited bimodal mixed-scale entry in the 450 deduplicated records:

| Variable | Raw Pattern Observed | Conversion Rule | Before Cleaning (Mean / SD / Range) | After Cleaning (Mean / SD / Range) |
| :--- | :--- | :--- | :--- | :--- |
| `AnnInc` | 344 rows in thousands (`22.1`–`153.5`); 84 rows in raw units (`23,300`–`146,700`) | Divide values `> 1000` by `1,000` (`AnnInc_k`) | `13,678.97` / `32,711.57` / `22.1`–`146,700` | `71.09` / `39.04` / `22.1`–`153.5` |
| `OnlineShare` | 263 rows as decimal proportions (`0.01`–`0.82`); 177 rows as integer percentages (`1`–`83`); 10 zeros | Multiply values `< 1` by `100` (`OnlineShare_pct`) | `16.01` / `24.01` / `0.0`–`83.0` | `37.83` / `21.82` / `0.0`–`83.0` |

**Assumption on `OnlineShare == 1`:** Three customers (`C1392`, `C1431`, `C1389`) had an exact value of `1`. Every fractional proportion in the dataset is strictly `<= 0.82`, and these three customers are aged 54–69 with low annual incomes (`32.0k`–`33.6k`) and small baskets (`Rs. 511`–`891`), matching the older in-store cohort whose online shares fall in `0%`–`15%`. Treating `1` as `1%` rather than `100%` avoids fabricating three false 100%-online outliers.

### 2.4 Feature Exclusion, Missing-Row Removal & Outlier Audit
- **Excluded administrative fields:** `CustID` (identifier), `note` (audit workflow tag), and `grp` (constant `"B-07"` across all 472 rows, zero variance) were excluded from clustering.
- **Incomplete records removed:** Among the 450 unique customers, 74 missed at least one required clustering feature (`AnnInc`: 22, `SpendScr`: 31, `visits/mo`: 27), leaving **376 complete records (83.56% retention)** for modeling.
- **Outliers & validity checks:** Zero records failed domain bounds (negative numbers, age outside `18–100`, spending score outside `1–100`, online share outside `0–100%`). Under `1.5 * IQR` fences, 50 high-basket values (`Rs. 2,914`–`4,373`, driven naturally by the affluent high-spend cluster) and 2 high-visit records (`C1379` and `C1193`, both `visits_mo = 21.0`) were flagged for transparency and **retained** because 21 monthly visits (~5/week) is behaviorally plausible.

---

## 3. Methodology

1. **Feature Standardization:** All 6 numeric features (`Age`, `AnnInc_k`, `SpendScr`, `visits_mo`, `AvgBasket`, `OnlineShare_pct`) were Z-score standardized (`StandardScaler`) prior to clustering and PCA so high-magnitude variables such as `AvgBasket` (hundreds to thousands of Rs.) do not overpower `visits_mo` or `Age`.
2. **K-Means & Cluster Selection:** Evaluated `KMeans(random_state=42, n_init=20)` for `k = 2..10` using within-cluster inertia (elbow method), silhouette score, Calinski-Harabasz index, Davies-Bouldin index, and minimum cluster size.
3. **Dimensionality Reduction (PCA):** Applied 2-component PCA on the standardized 6D feature space to visualize customer separation and interpret dominant variance axes.
4. **Correlation Analysis:** Computed pairwise Pearson correlations across the 6 standardized/cleaned variables to identify linear associations while explicitly distinguishing correlation from causation.

---

## 4. Findings

### 4.1 Model Selection (`k = 2` to `10`)

| *k* | Inertia (WCSS) | Silhouette Score | Calinski-Harabasz | Davies-Bouldin | Min Cluster Size |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 2 | 1,276.16 | 0.4107 | 287.16 | 1.0134 | 146 |
| 3 | 792.72 | 0.4962 | 344.26 | 0.8356 | 66 |
| 4 | 489.04 | 0.5213 | 448.03 | 0.7098 | 66 |
| **5** | **271.66** | **0.6171** | **677.49** | **0.5623** | **66** |
| 6 | 207.45 | 0.6280 | 730.73 | 0.5144 | 2 |
| 7 | 195.31 | 0.5582 | 648.88 | 0.8101 | 2 |

- **Why `k = 5` is selected:** Inertia drops steeply through `k = 5` (`1,276.16 -> 792.72 -> 489.04 -> 271.66`) and flattens sharply afterward (`207.45`, `195.31`, `184.26`), forming a clear elbow at `k = 5`. Silhouette score also jumps substantially from `0.5213` (`k = 4`) to `0.6171` (`k = 5`), with all 5 clusters well populated (`66` to `89` customers). Although `k = 6` raises silhouette slightly to `0.6280`, inspection shows it achieves this solely by splitting off the 2 extreme `visits_mo = 21.0` records into a 2-customer micro-cluster—not a viable marketing segment. Therefore, **5 clusters are strongly supported by the data**.

### 4.2 Customer Segment Profiles (`k = 5`, `n = 376`)

| Cluster | Customers | Share (%) | Mean Age | Mean Income (k) | Mean Spend Score | Mean Visits/mo | Mean Basket (Rs.) | Mean Online (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C1: Affluent High Spenders** | 66 | 17.6% | 41.5 | 122.0 | 85.1 | 6.1 | 3,214 | 40.7% |
| **C2: Affluent Cautious Shoppers** | 72 | 19.1% | 48.1 | 114.2 | 20.2 | 2.2 | 804 | 20.8% |
| **C3: Balanced Mid-Market** | 89 | 23.7% | 36.3 | 59.4 | 49.5 | 4.0 | 1,489 | 45.6% |
| **C4: Senior In-Store Budget** | 74 | 19.7% | 64.4 | 35.1 | 31.2 | 2.9 | 698 | 9.0% |
| **C5: Young Digital Enthusiasts** | 75 | 19.9% | 24.9 | 29.3 | 78.3 | 9.7 | 899 | 67.6% |

### 4.3 PCA 2D Projection
The first two principal components capture **80.93%** of total standardized variance:
- **PC1 (53.69% variance):** Channel & Engagement axis — positive loadings on `OnlineShare_pct` (`+0.507`), `SpendScr` (`+0.499`), `visits_mo` (`+0.456`), and negative loading on `Age` (`-0.474`). Separates younger, frequent, digitally active shoppers from older, lower-frequency in-store shoppers.
- **PC2 (27.24% variance):** Purchasing Power & Basket axis — strong positive loadings on `AnnInc_k` (`+0.695`) and `AvgBasket` (`+0.663`). Separates affluent big-basket shoppers from budget-constrained segments.

### 4.4 Correlation Analysis (Non-Causal)
Strongest observed linear correlations among the 376 cleaned customers:
- **`Age` vs. `OnlineShare_pct` (`r = -0.856`):** Older customers in this sample have markedly lower online purchase shares.
- **`SpendScr` vs. `OnlineShare_pct` (`r = +0.713`)** and **`SpendScr` vs. `visits_mo` (`r = +0.687`):** Higher spending scores tend to co-occur with higher visit frequency and online share.
- **`Age` vs. `SpendScr` (`r = -0.613`)** and **`Age` vs. `visits_mo` (`r = -0.584`):** Younger shoppers in the sample visit more often and hold higher spending scores.
- **`AnnInc_k` vs. `AvgBasket` (`r = +0.557`):** Higher income correlates moderately with larger average baskets, whereas `AnnInc_k` vs. `SpendScr` is near zero (`r = -0.054`) because affluent customers split cleanly into high-spending (C1) and cautious low-spending (C2) groups.

> **Causation Caveat:** All reported correlations are observational linear associations within a single cross-sectional sample (`n = 376`). Correlation does not establish cause—for instance, promoting online channels will not automatically raise spending scores, and age/income differences likely reflect underlying lifestyle, household, and product-category preferences not measured here.

---

## 5. Limitations

1. **Missingness (`16.44%` of unique customers excluded):** Dropping 74 incomplete records (`450 -> 376`) assumes missing values in `AnnInc`, `SpendScr`, and `visits/mo` do not systematically omit a distinct hidden segment.
2. **Unspecified Currency Unit for `AnnInc`:** The raw workbook labels `AvgBasket` in `Rs` but does not state whether `AnnInc` thousands represent INR (e.g., `Rs. 22.1k–153.5k` per month or `k` USD-equivalent benchmark). Scale harmonization restores internal consistency without assuming an unverified currency label.
3. **Cross-sectional snapshot:** No timestamps, product categories, or margin data are present, limiting retention or LTV trend inference.
4. **K-means spherical assumption:** K-means assumes roughly convex clusters of comparable variance in standardized space, though silhouette (`0.6171`) and Ward clustering confirm strong natural separation.

---

## 6. Conclusion

Cleaning, deduplication, and scale harmonization transformed a noisy 472-row spreadsheet into 376 high-integrity customer profiles. K-means clustering on standardized features strongly supports **5 distinct, evenly sized customer segments**—separating high-potential **Affluent Cautious Shoppers** (19.1% of customers, high income yet low spend score) as a prime upsell opportunity alongside loyal **Affluent High Spenders** (17.6%) and high-frequency **Young Digital Enthusiasts** (19.9%).
