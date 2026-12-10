# Who's Really Shopping? — Mall Customer Segmentation Analytics

A reproducible data analytics minor project that cleans messy retail loyalty-card records, uncovers natural customer segments using standardized K-means clustering and PCA, and presents the findings through an interactive Streamlit + Plotly dashboard.

---

## Project Overview

Mall loyalty datasets collected across systems often suffer from mixed units, formatted text strings, duplicate IDs, and missing-value placeholders. Using `07_Whos_Really_Shopping.xlsx` (`472` raw rows covering `450` unique customers), this project implements:

1. **Auditable Data Cleaning (`src/cleaning.py`)**
   - Preserves the raw workbook unchanged.
   - Parses formatted ages (`44 y` -> `44`) and Rupee baskets (`Rs.3,242` -> `3242`).
   - Normalizes missing tokens (`N/A`, `null`, `?`, `-`, blank) and trims whitespace on `CustID`.
   - Deduplicates repeated `CustID`s by keeping the most complete record (`472 -> 450`).
   - Harmonizes bimodal scales for `AnnInc` (units -> thousands) and `OnlineShare` (decimals -> `0–100%`, preserving exact `1` as `1%`).
   - Drops rows missing required clustering fields (`450 -> 376`), excludes administrative columns (`CustID`, `note`, constant `grp = 'B-07'`), and flags IQR outliers without deleting valid unusual shoppers (`visits/mo = 21.0`).
2. **Clustering & Dimensionality Reduction (`src/analysis.py`)**
   - Z-score standardizes all 6 numeric features (`StandardScaler`).
   - Evaluates K-means across `k = 2..10` using Elbow inertia, Silhouette, Calinski-Harabasz, and Davies-Bouldin scores (`k = 5` selected with Silhouette `0.6171` and balanced segments of `66–89` customers).
   - Projects customers onto a 2D PCA map (`80.93%` combined variance explained) and computes Pearson correlations with explicit non-causal interpretation.
3. **Interactive Dashboard (`app.py`)**
   - Accepts the workbook via browser file upload **or** a local file path (`data/raw/07_Whos_Really_Shopping.xlsx`).
   - Includes KPI cards, interactive 2D PCA scatter plot with hover details & Customer ID search, cluster size/profile comparisons, Elbow & Silhouette charts, correlation heatmap, filterable customer table with CSV export, and a full data-quality audit tab.

---

## Folder Structure

```text
DAV-MINOR-PROJECT/
├── app.py                              # Interactive Streamlit dashboard
├── requirements.txt                    # Python dependencies
├── DATA_DICTIONARY.md                  # Schema, units, cleaning & derived fields
├── README.md                           # Project guide & setup instructions
├── .gitignore                          # Excludes raw/processed customer data & secrets
├── data/
│   ├── raw/                            # Place 07_Whos_Really_Shopping.xlsx locally (gitignored)
│   └── processed/                      # Cleaned CSV & summary JSON generated locally (gitignored)
├── notebooks/
│   └── 01_customer_analysis.ipynb      # Executed EDA, cleaning, dendrogram, K-means & PCA notebook
├── reports/
│   └── mini_project_report.md          # Written project report (methods, findings, limitations)
├── src/
│   ├── __init__.py
│   ├── config.py                       # Paths, feature definitions, and constants
│   ├── cleaning.py                     # Parsing, deduplication, scale conversion & quality summary
│   ├── analysis.py                     # Standardization, K-means sweep, PCA, Ward & correlations
│   └── run_pipeline.py                 # CLI runner to export cleaned & segmented datasets
└── tests/
    └── test_pipeline.py                # Automated unit & integration tests
```

---

## Installation & Setup

### 1. Clone the repository & create a virtual environment

```bash
git clone https://github.com/Adarsh-Maurya123/DAV-MINOR-PROJECT.git
cd DAV-MINOR-PROJECT
python -m venv .venv
```

Activate the virtual environment:
- **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source .venv/bin/activate`

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Provide the workbook locally (privacy-first)

Because customer-level data is excluded from GitHub by default via `.gitignore`, either:
- Place `07_Whos_Really_Shopping.xlsx` inside `data/raw/07_Whos_Really_Shopping.xlsx`, **or**
- Launch the dashboard and upload `07_Whos_Really_Shopping.xlsx` directly in the sidebar uploader.

---

## Running the Project

### Run the Interactive Dashboard

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`).

### Run the Reproducible Analysis Pipeline (CLI)

```bash
python -m src.run_pipeline
```

This writes `whos_really_shopping_cleaned.csv`, `customer_segments.csv`, and `analysis_summary.json` into `data/processed/`.

### Run Automated Tests

```bash
python -m pytest -v
```

### Open the Exploratory Notebook

```bash
jupyter notebook notebooks/01_customer_analysis.ipynb
```

---

## Uploading to GitHub

1. Verify `data/raw/07_Whos_Really_Shopping.xlsx` and `data/processed/*` are ignored before committing:
   ```bash
   git init
   git status
   ```
2. Stage and commit the code, notebook, report, and documentation:
   ```bash
   git add .
   git commit -m "Initial commit: Who's Really Shopping customer segmentation project"
   ```
3. Push to the GitHub repository (`Adarsh-Maurya123/DAV-MINOR-PROJECT`):
   ```bash
   git branch -M main
   git remote add origin https://github.com/Adarsh-Maurya123/DAV-MINOR-PROJECT.git
   git push -u origin main
   ```

---

## Deployment (Streamlit Community Cloud)

Because `data/raw/07_Whos_Really_Shopping.xlsx` is excluded from GitHub by `.gitignore`, `app.py` supports loading the workbook automatically from **Streamlit Cloud Secrets** (`WORKBOOK_B64`) so viewers and evaluators see the populated dashboard immediately without uploading the file or storing customer data in GitHub.

1. Generate a base64 string locally from your workbook (PowerShell):
   ```powershell
   $b64 = [Convert]::ToBase64String([IO.File]::ReadAllBytes("data\raw\07_Whos_Really_Shopping.xlsx"))
   "WORKBOOK_B64 = `"$b64`"" | Set-Clipboard
   ```
2. Open [Streamlit Community Cloud](https://share.streamlit.io/) and sign in with GitHub (`Adarsh-Maurya123`).
3. Click **Create app** -> **Yup, I have an app** and configure:
   - **Repository:** `Adarsh-Maurya123/DAV-MINOR-PROJECT`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **Python version (Advanced settings):** `3.12` (recommended)
   - **Secrets (Advanced settings -> Secrets):** Paste the `WORKBOOK_B64 = "..."` line from your clipboard.
4. Click **Deploy!** Visitors opening the app URL will immediately see the live dashboard populated from your secret, while anyone can still upload another `.xlsx` file in the sidebar.

---

## Privacy & Security

- Raw and customer-level processed files are excluded by `.gitignore` by default so customer records are not pushed to GitHub unless explicitly authorized.
- No API keys, tokens, or credentials are used or stored anywhere in the repository.
