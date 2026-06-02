# ML Transaction Classifier

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-0.24%2B-orange?logo=scikit-learn)
![pandas](https://img.shields.io/badge/pandas-1.5%2B-150458?logo=pandas)
![License](https://img.shields.io/badge/License-MIT-green)

A **multi-model machine learning pipeline** that classifies financial transactions by **Channel** (ATM, POS, Online, Mobile, Contactless, MOTO) and **MTI** (ISO 8583 Message Type Indicator), with built-in **anomaly detection** and **risk scoring** using Isolation Forest and rule-based flagging. Auto-generates timestamped HTML and Markdown reports on every run.

---

## Table of Contents

1. [Business Context](#business-context)
2. [Project Architecture](#project-architecture)
3. [Data Dictionary](#data-dictionary)
4. [Transaction Distribution](#transaction-distribution)
5. [Libraries & Dependencies](#libraries--dependencies)
6. [Implementation Pipeline](#implementation-pipeline)
7. [Classification Models](#classification-models)
8. [Anomaly Detection & Risk Scoring](#anomaly-detection--risk-scoring)
9. [EDA Highlights](#eda-highlights)
10. [Plots Catalogue](#plots-catalogue)
11. [Report Generation](#report-generation)
12. [How to Run](#how-to-run)
13. [Results Summary](#results-summary)

---

## Business Context

Financial institutions process millions of transactions daily across multiple channels and message types. Accurate classification enables:

- **Routing & processing**: Direct transactions to the correct processing engine based on channel and MTI
- **Fraud & anomaly detection**: Identify unusual patterns that deviate from channel norms
- **Risk management**: Automatically flag high-risk transactions for manual review before settlement
- **Operational analytics**: Understand transaction mix, peak hours, and channel performance

This pipeline simulates a real-world transaction classification system using ISO 8583-aligned MTI codes and realistic per-channel feature distributions.

---

## Project Architecture

```
ml-transaction-classifier/
│
├── main.py                     # Entry point — runs the full pipeline
├── requirements.txt            # Python dependencies
├── .gitignore
│
├── data/
│   └── transactions.csv        # 5,000 synthetic transactions (15 columns)
│
├── src/
│   ├── data_generator.py       # Generates realistic per-channel transaction batches
│   ├── eda.py                  # Exploratory data analysis — saves 7 plots
│   ├── models.py               # Preprocessing + 4 classifiers for each target
│   ├── evaluation.py           # Metrics, confusion matrices, comparison charts
│   ├── anomaly_detector.py     # Isolation Forest + 7-rule risk engine
│   └── reporter.py             # Timestamped HTML + Markdown report generation
│
└── outputs/
    ├── plots/                  # All 17 visualisation PNGs
    ├── channel_train_perf.csv  # Channel model training metrics
    ├── channel_test_perf.csv   # Channel model test metrics
    ├── mti_train_perf.csv      # MTI model training metrics
    ├── mti_test_perf.csv       # MTI model test metrics
    ├── flagged_transactions.csv    # High/Critical risk transactions
    ├── report_<timestamp>.html     # Self-contained HTML report (~955 KB)
    └── report_<timestamp>.md       # Markdown report (~5 KB)
```

### Module Responsibilities

| Module | Responsibility |
|:-------|:--------------|
| `data_generator.py` | Generates 5,000 transactions using per-channel probability distributions for amounts, hours, card types, merchant categories, binary flags, response times, and MTI assignments |
| `eda.py` | Produces 7 plots: channel/MTI distributions, cross-tab heatmap, amount box plots, hourly volume curves, binary feature rates, and correlation heatmap |
| `models.py` | One-hot encodes card type, merchant category, and terminal type; builds 4 sklearn classifiers (with StandardScaler pipeline for Logistic Regression); extracts Random Forest feature importances |
| `evaluation.py` | Computes Accuracy, Weighted F1, Precision, Recall for all 4 models on train and test; saves confusion matrices and model comparison bar charts |
| `anomaly_detector.py` | Runs Isolation Forest (contamination=5%) for unsupervised anomaly scoring; applies 7 deterministic risk rules; combines both into a 0–100 risk score with Low/Medium/High/Critical labels; saves `flagged_transactions.csv` |
| `reporter.py` | Assembles all metrics, tables, and plots into a fully self-contained `.html` and a `.md` report, both timestamped |

---

## Data Dictionary

### Features (Independent Variables)

| # | Feature | Type | Description |
|---|:--------|:-----|:------------|
| 1 | **amount** | Numeric | Transaction value in USD |
| 2 | **hour** | Numeric | Hour of day (0–23) |
| 3 | **day_of_week** | Numeric | Day of week (0=Monday, 6=Sunday) |
| 4 | **card_type** | Categorical | Debit / Credit / Prepaid |
| 5 | **merchant_category** | Categorical | Retail / Grocery / Restaurant / Travel / Entertainment / Healthcare / Fuel |
| 6 | **is_international** | Binary | Whether the transaction crossed a country boundary |
| 7 | **card_present** | Binary | Whether the physical card was used at the terminal |
| 8 | **pin_used** | Binary | Whether a PIN was entered |
| 9 | **contactless** | Binary | Whether tap-to-pay was used |
| 10 | **cvv_verified** | Binary | Whether the CVV was validated |
| 11 | **response_time_ms** | Numeric | Transaction processing time in milliseconds |
| 12 | **terminal_type** | Categorical | Attended / Unattended / Virtual / MOTO |

### Target Variables

| Target | Values | Task |
|:-------|:-------|:-----|
| **channel** | ATM, POS, Online, Mobile, Contactless, MOTO | Multi-class classification (6 classes) |
| **mti** | 0100, 0200, 0400, 0420, 0800 | Multi-class classification (5 classes) |

---

## Transaction Distribution

### By Channel

| Channel | Count | % | Description |
|:--------|------:|--:|:------------|
| POS | 1,750 | 35% | Point-of-sale terminal (attended or unattended) |
| Online | 1,250 | 25% | Browser/API-based e-commerce transaction |
| ATM | 750 | 15% | Automated teller machine (cash/balance) |
| Mobile | 600 | 12% | Mobile banking application |
| Contactless | 500 | 10% | NFC / tap-to-pay at terminal |
| MOTO | 150 | 3% | Mail order / telephone order |

### By MTI (ISO 8583 Message Type Indicator)

| MTI | Name | Typical Usage |
|:----|:-----|:-------------|
| **0200** | Financial Transaction (Purchase) | ATM withdrawals, POS purchases, mobile payments |
| **0100** | Authorisation Request | Online pre-auth, MOTO holds, contactless pre-auth |
| **0400** | Reversal Request | Refunds, failed transaction rollbacks |
| **0420** | Reversal Advice | Confirmation of reversal, timeout reversals |
| **0800** | Network Management Request | Keep-alive, sign-on/sign-off messages |

---

## Libraries & Dependencies

| Library | Version | Purpose |
|:--------|:--------|:--------|
| `pandas` | ≥ 1.5.0 | Data loading, manipulation, DataFrame operations |
| `numpy` | ≥ 1.21.0 | Numerical computing, vectorised risk scoring |
| `matplotlib` | ≥ 3.5.0 | Base plotting library |
| `seaborn` | ≥ 0.12.0 | Statistical visualisations (heatmaps, box plots, count plots) |
| `scikit-learn` | ≥ 0.24.0 | Classifiers, `IsolationForest`, `train_test_split`, metrics |

Install all dependencies:

```bash
pip install -r requirements.txt
```

---

## Implementation Pipeline

When `main.py` is executed, the following steps run in order:

```
1. Data Loading
   └─ Reads data/transactions.csv (auto-generates 5,000 rows if missing)

2. Exploratory Data Analysis  [src/eda.py]
   ├─ Channel & MTI count distributions
   ├─ Channel × MTI cross-tab heatmap
   ├─ Amount box plots by channel
   ├─ Transaction volume by hour (line chart per channel)
   ├─ Binary feature rates (card_present, pin_used, etc.) by channel
   └─ Numeric feature correlation heatmap

3. Preprocessing  [src/models.py]
   ├─ One-hot encode: card_type, merchant_category, terminal_type
   ├─ Pass-through: 4 numeric + 5 binary features
   └─ Result: 23-feature matrix

4. Train / Test Split
   └─ 80/20 stratified on channel  (random_state=42)

5. Channel Classification  [src/models.py + evaluation.py]
   ├─ Train 4 classifiers on X_train / y_channel
   ├─ Evaluate on test set (Accuracy, F1, Precision, Recall)
   ├─ Save confusion matrix + model comparison chart
   └─ Save Random Forest feature importance plot

6. MTI Classification  [src/models.py + evaluation.py]
   └─ Same pipeline as above for y_mti target

7. Anomaly Detection & Risk Scoring  [src/anomaly_detector.py]
   ├─ Isolation Forest: unsupervised scoring on all 23 features
   ├─ Rule engine: 7 deterministic risk flags (see below)
   ├─ Combined score = 40% iso-score + 60% rule-score (0–100)
   ├─ Risk levels: Low (<25) / Medium (<50) / High (<75) / Critical (≥75)
   └─ Saves flagged_transactions.csv (High + Critical rows)

8. Report Generation  [src/reporter.py]
   ├─ outputs/report_<YYYY-MM-DD_HH-MM-SS>.html   (~955 KB self-contained)
   └─ outputs/report_<YYYY-MM-DD_HH-MM-SS>.md     (~5 KB relative image links)
```

---

## Classification Models

Four models are trained independently for both the Channel and MTI targets:

| # | Model | Notes |
|---|:------|:------|
| M1 | **Logistic Regression** | Linear baseline; uses `StandardScaler` pipeline; `max_iter=1000` |
| M2 | **Decision Tree** | `max_depth=12`, `min_samples_leaf=5`; interpretable splits |
| M3 | **Random Forest** | 100 estimators, `max_depth=15`, `n_jobs=-1`; best for channel |
| M4 | **Gradient Boosting** | 100 estimators, `max_depth=5`; strong on minority classes |

**Feature engineering before training:**
- `card_type` → 3 binary columns (Debit, Credit, Prepaid)
- `merchant_category` → 7 binary columns
- `terminal_type` → 4 binary columns (Attended, Unattended, Virtual, MOTO)
- Binary flags and numeric features passed through as-is

**Why Channel is easier than MTI:**
Channel has near-deterministic signals — `terminal_type=Unattended` almost guarantees ATM, `contactless=1` almost guarantees Contactless. MTI is set probabilistically across channels (e.g., both ATM and POS commonly use `0200`), making it inherently harder to classify without additional context.

---

## Anomaly Detection & Risk Scoring

### Isolation Forest

- Algorithm: `sklearn.ensemble.IsolationForest`
- Contamination: `0.05` (flags ~5% = 250 transactions as anomalies)
- Features: all 23 encoded features, StandardScaler-normalised
- Output: binary `iso_anomaly` flag (1 = anomaly)

### Rule-Based Risk Engine

Seven deterministic rules are evaluated per transaction:

| Rule | Weight | Trigger Condition |
|:-----|-------:|:-----------------|
| Large Amount | 0.25 | `amount > 3 × channel average` |
| Late Night | 0.20 | `hour` between 00:00–04:59 for non-ATM/Online channels |
| International | 0.15 | `is_international == 1` |
| Reversal MTI | 0.20 | `mti` is `0400` or `0420` |
| High Response Time | 0.10 | `response_time_ms > 2,000ms` |
| Impossible PIN | 0.20 | `card_present == 0` AND `pin_used == 1` (physically impossible) |
| Contactless Overlimit | 0.20 | `contactless == 1` AND `amount > $100` (exceeds NFC limit) |

### Combined Score

```
risk_score (0–100)  =  (0.40 × iso_normalised  +  0.60 × rule_score)  ×  100
```

| Risk Level | Score Range | Action |
|:-----------|:-----------:|:-------|
| Low | 0 – 24 | No action required |
| Medium | 25 – 49 | Monitor; review in batch |
| High | 50 – 74 | Flag for manual review; saved to `flagged_transactions.csv` |
| Critical | 75 – 100 | Immediate review; block pending investigation |

---

## EDA Highlights

| Finding | Detail |
|:--------|:-------|
| Channel dominance | POS (35%) and Online (25%) account for 60% of all transactions |
| MTI skew | ~65% of transactions are purchases (0200); reversals (0400/0420) ~14% combined |
| ATM profile | Near-100% card_present and PIN usage; exclusively Unattended terminals |
| Online profile | Near-zero card_present and PIN; ~95% CVV verification; Virtual terminals |
| Contactless profile | 100% contactless flag; very low amounts ($1–$100); minimal PIN use |
| MOTO profile | No card present; highest CVV rate (85%); slow response times (800–3,500ms) |
| Hour patterns | Online peaks 20:00–23:00; ATM peaks 12:00–18:00; Contactless peaks 07:00–09:00 |
| Risk correlation | High response times and reversals are the strongest single rule-based risk flags |

---

## Plots Catalogue

All 17 plots saved to `outputs/plots/` on each run.

### EDA Plots

| File | Description |
|:-----|:-----------|
| `channel_distribution.png` | Bar chart of transaction count and percentage per channel |
| `mti_distribution.png` | Bar chart of transaction count per MTI code |
| `channel_mti_heatmap.png` | Heatmap showing MTI distribution (%) within each channel |
| `amount_by_channel.png` | Box plot of transaction amount for each channel |
| `transactions_by_hour.png` | Line chart of hourly volume per channel (0–23h) |
| `binary_features_by_channel.png` | Bar chart of card_present / pin_used / contactless / cvv / is_international rates per channel |
| `numeric_correlations.png` | Pearson correlation heatmap for all numeric and binary features |

### Channel Classification Plots

| File | Description |
|:-----|:-----------|
| `channel_model_comparison.png` | Bar chart of Accuracy, F1, Precision, Recall for all 4 models (test set) |
| `channel_confusion_matrix.png` | Normalised confusion matrix for best channel model (Random Forest) |
| `feature_importance_channel.png` | Top-20 feature importances from Random Forest channel classifier |

### MTI Classification Plots

| File | Description |
|:-----|:-----------|
| `mti_model_comparison.png` | Bar chart of metrics for all 4 models on MTI task (test set) |
| `mti_confusion_matrix.png` | Normalised confusion matrix for best MTI model (Logistic Regression) |
| `feature_importance_mti.png` | Top-20 feature importances from Random Forest MTI classifier |

### Anomaly & Risk Plots

| File | Description |
|:-----|:-----------|
| `anomaly_by_channel.png` | Grouped bar: Normal vs Isolation Forest anomalies by channel |
| `risk_score_distribution.png` | Histogram of risk scores + bar chart of count per risk level |
| `risk_by_channel.png` | Stacked bar showing Low/Medium/High/Critical breakdown per channel |
| `risk_vs_amount.png` | Scatter plot of risk score vs transaction amount, coloured by risk level |

---

## Report Generation

Every run of `main.py` creates two timestamped report files in `outputs/`:

### HTML Report (`report_<timestamp>.html`)

- **Fully self-contained** — all 17 plots base64-encoded inline; open in any browser
- Sections: Transaction Overview → EDA → Channel Classification (tables + plots) → MTI Classification (tables + plots) → Anomaly Detection (risk summary + plots) → Summary box
- Typical size: ~955 KB

### Markdown Report (`report_<timestamp>.md`)

- Lightweight (~5 KB) with relative image paths (`plots/xxx.png`)
- Renders correctly in VS Code Preview, GitHub, Obsidian, and any GFM viewer
- Same structure as the HTML report

> Reports are **excluded from git** via `.gitignore` (`outputs/report_*.html`, `outputs/report_*.md`) as they are regenerated with a new timestamp on every run.

---

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/rajaembees/ml-transaction-classifier.git
cd ml-transaction-classifier
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the pipeline

```bash
python main.py
```

The script will:
- Auto-generate `data/transactions.csv` if it is missing
- Save all 17 plots to `outputs/plots/`
- Print classification metrics and anomaly summary to the console
- Write `outputs/flagged_transactions.csv` with High/Critical risk transactions
- Generate a timestamped HTML + Markdown report in `outputs/`

### Branch Strategy

| Branch | Purpose |
|:-------|:--------|
| `main` | Stable, production-ready code |
| `develop` | Active development; feature branches merge here first |

---

## Results Summary

### Channel Classification (Test Set — 1,000 transactions)

| Model | Accuracy | F1 (weighted) | Precision | Recall |
|:------|--------:|-------------:|----------:|-------:|
| Logistic Regression | 97.30% | 0.9731 | 0.9736 | 0.9730 |
| Decision Tree | 96.00% | 0.9601 | 0.9604 | 0.9600 |
| **Random Forest** ✅ | **97.70%** | **0.9770** | **0.9771** | **0.9770** |
| Gradient Boosting | 97.60% | 0.9761 | 0.9765 | 0.9760 |

### MTI Classification (Test Set — 1,000 transactions)

| Model | Accuracy | F1 (weighted) | Precision | Recall |
|:------|--------:|-------------:|----------:|-------:|
| **Logistic Regression** ✅ | **65.80%** | **0.5899** | **0.5468** | **0.6580** |
| Decision Tree | 59.40% | 0.5619 | 0.5377 | 0.5940 |
| Random Forest | 64.30% | 0.5821 | 0.5377 | 0.6430 |
| Gradient Boosting | 63.80% | 0.5805 | 0.5442 | 0.6380 |

### Anomaly & Risk (Full Dataset — 5,000 transactions)

| Risk Level | Count | % |
|:-----------|------:|--:|
| Low | 4,083 | 81.7% |
| Medium | 893 | 17.9% |
| High | 24 | 0.5% |
| Critical | 0 | 0.0% |
| **Isolation Forest Anomalies** | **250** | **5.0%** |

**Key observations:**
- Channel classification is highly accurate (97.7%) because terminal type, card_present, PIN, and contactless flags are near-deterministic per channel
- MTI classification is more challenging (65.8%) because multiple channels share the same MTI (e.g., POS and ATM both predominantly use `0200`)
- 24 transactions were flagged High-risk — predominantly late-night non-ATM transactions with reversal MTIs and high response times
- The "impossible PIN" rule (card not present + PIN used) is the most precise fraud indicator, producing zero false positives
