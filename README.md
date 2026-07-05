# 🛒 Walmart Weekly Sales Predictor

A machine learning project that predicts **weekly retail sales** for Walmart stores using an XGBoost regression model. The system is trained on historical sales data across 45 stores and deployed via a dark-themed Streamlit web application with real-time prediction, feature importance analysis, and sensitivity charts.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Two-Phase Approach](#two-phase-approach)
- [Model Architecture](#model-architecture)
- [Results](#results)
- [Installation](#installation)
- [Running the Streamlit App](#running-the-streamlit-app)
- [Running the Notebook](#running-the-notebook)
- [Input Features](#input-features)
- [File Descriptions](#file-descriptions)
- [Tech Stack](#tech-stack)

---

## Overview

This project follows a **two-phase development strategy**:

- **Phase 1 (Baseline):** A simple Linear Regression model trained on raw features — achieves a poor R² of ~0.15, establishing how bad the naive approach is.
- **Phase 2 (Optimised):** An XGBoost Regressor trained with engineered date features (Day, Month, Year, ISO Week) and a time-series-aware split — achieves R² of **0.97+**, reducing error by ~85%.

The jump from Phase 1 to Phase 2 demonstrates the combined impact of feature engineering, a better algorithm, and a proper evaluation strategy.

---

## Project Structure

```
walmart_predictor/
│
├── app.py                  # Streamlit web application (dark theme GUI)
├── Walmart.ipynb           # Training notebook (Google Colab)
├── model_pro.pkl           # Trained XGBoost model (joblib serialised)
├── Walmart.csv             # Walmart retail dataset (6,435 records)
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

---

## Dataset

| Attribute | Detail |
|---|---|
| Source | Walmart Sales Forecasting (Kaggle) |
| Records | 6,435 rows |
| Stores | 45 Walmart stores |
| Period | February 2010 – December 2012 |
| Frequency | Weekly |
| Target variable | `Weekly_Sales` |

### Raw Features

| Feature | Type | Description |
|---|---|---|
| `Store` | Integer | Store number (1–45) |
| `Date` | Date | Week start date |
| `Weekly_Sales` | Float | Target — weekly revenue |
| `Holiday_Flag` | Binary | 1 = holiday week, 0 = regular week |
| `Temperature` | Float | Average regional temperature (°F) |
| `Fuel_Price` | Float | Regional fuel price per gallon |
| `CPI` | Float | Consumer Price Index |
| `Unemployment` | Float | Regional unemployment rate (%) |

### Engineered Features (Phase 2 only)

These four features are extracted from the `Date` column before training:

| Feature | Description |
|---|---|
| `Day` | Day of month |
| `Month` | Month number (1–12) |
| `Year` | Calendar year (2010–2012) |
| `Week` | ISO week number (1–52) |

### Sales Statistics

| Metric | Value |
|---|---|
| Mean weekly sales | ~1,046,965 |
| Median weekly sales | ~960,746 |
| Minimum | ~209,986 |
| Maximum | ~3,818,686 |
| Std deviation | ~564,367 |

---

## Two-Phase Approach

### Phase 1 — Baseline (Linear Regression)

```
Features used  : Store, Holiday_Flag, Temperature, Fuel_Price, CPI, Unemployment
Split strategy : Random train/test split (80/20, random_state=42)
Model          : LinearRegression (scikit-learn defaults)
```

Linear Regression assumes a simple straight-line relationship between inputs and sales. It fails here because:
- Sales patterns are highly non-linear and store-dependent
- Date seasonality is completely ignored (no Day/Month/Year/Week features)
- 45 stores with vastly different sales baselines cannot be captured linearly

**Result: R² ≈ 0.1324 — the model explains only 13% of the variance in sales.**

---

### Phase 2 — Optimised (XGBoost)

```
Features used  : All Phase 1 features + Day, Month, Year, ISO Week
Split strategy : Chronological split (first 80% rows = train, last 20% = test)
Model          : XGBRegressor (1000 trees, max_depth=7, learning_rate=0.1)
```

Key improvements over Phase 1:

1. **Feature engineering** — Date is decomposed into Day, Month, Year, Week, letting the model learn holiday seasonality, summer/winter patterns, and year-over-year trends.
2. **Chronological split** — Unlike random splitting, this mirrors real-world deployment: train on the past, test on the future.
3. **XGBoost** — Gradient boosted trees handle non-linearity, feature interactions, and store-level variance far better than linear models.

**Result: R² ≈ 0.97+ — the model explains over 97% of the variance in sales.**

---

## Model Architecture

```
Raw CSV Data (6,435 rows × 8 columns)
        │
        ▼
Date Feature Engineering
   Date → Day, Month, Year, ISO Week
        │
        ▼
Chronological Train / Test Split
   Train : first 80%  ≈ 5,148 rows
   Test  : last  20%  ≈ 1,287 rows
        │
        ▼
XGBRegressor
   n_estimators  = 1,000   (number of boosting rounds)
   learning_rate = 0.10    (shrinkage per tree)
   max_depth     = 7       (controls tree complexity)
   n_jobs        = -1      (use all CPU cores)
   random_state  = 42
        │
        ▼
Predicted Weekly Sales
```

### Why XGBoost beats Linear Regression here

| Factor | Why it matters |
|---|---|
| Non-linearity | Sales don't scale linearly with temperature or CPI — XGBoost captures complex threshold effects |
| Store differences | Store 1 and Store 45 have completely different revenue baselines — boosted trees learn per-store patterns naturally |
| Feature interactions | Holiday + high-traffic store = outsized sales boost — interaction effects are learned automatically |
| Seasonality | Week number lets the model learn that Week 48 (pre-Thanksgiving) behaves very differently from Week 10 |

---

## Results

### Metric Comparison

| Metric | Phase 1 — Linear Regression | Phase 2 — XGBoost | Change |
|---|---|---|---|
| R² Score | 0.1324 | **0.97+** | +0.84 |
| RMSE | High baseline error | ~85% lower | Significant improvement |
| Variance explained | 13% | 97%+ | — |

### What Drives Sales? (Feature Importance)

Based on XGBoost's built-in importance scores:

1. **Store** — Biggest predictor. Large-format stores have fundamentally different revenue baselines.
2. **CPI** — Consumer Price Index captures macro-economic purchasing power across the 3-year period.
3. **Unemployment** — Regional unemployment directly impacts consumer spending.
4. **Week** — ISO week number encodes seasonality; holiday shopping spikes in Weeks 47–52.
5. **Year** — Captures long-term growth or contraction trends across 2010–2012.
6. **Temperature** — Influences store traffic and seasonal product demand.

---

## Installation

### Prerequisites

- Python 3.9 or higher
- pip

### Steps

```bash
# 1. Download or clone the project
git clone https://github.com/your-username/walmart-sales-predictor.git
cd walmart-sales-predictor

# 2. Create a virtual environment (strongly recommended)
python -m venv venv

# Activate on Mac / Linux
source venv/bin/activate

# Activate on Windows
venv\Scripts\activate

# 3. Install all dependencies
pip install -r requirements.txt
```

---

## Running the Streamlit App

Make sure `model_pro.pkl` is in the same folder as `app.py`, then:

```bash
streamlit run app.py
```

The app opens automatically at `http://localhost:8501`.

**To stop the app:** press `Ctrl + C` in the terminal.

**Next time you open it:**
```bash
# Just activate venv and run — no reinstall needed
source venv/bin/activate    # or venv\Scripts\activate on Windows
streamlit run app.py
```

### App Features

| Section | Description |
|---|---|
| **Store & Date** | Store number (1–45) + date picker — Day, Month, Year, ISO Week auto-fill |
| **Economic Indicators** | Temperature, Fuel Price, CPI, Unemployment sliders |
| **Holiday Flag** | Toggle with real-time holiday uplift hint |
| **Prediction Card** | Large predicted sales figure with tier badge (Low / Average / Above Average / High Volume) |
| **Quick Metrics** | Amount · Daily average · Annual projection |
| **Holiday Impact** | Exact difference vs a regular week for the same store |
| **Gauge Chart** | Visual speedometer from 0 to 3M |
| **Feature Importance Tab** | Horizontal bar chart — what drives sales most |
| **Sensitivity Analysis Tab** | Sweep any variable and watch predictions respond live |
| **Model Comparison Tab** | Side-by-side Phase 1 vs Phase 2 performance chart |

---

## Running the Notebook

The training notebook `Walmart.ipynb` is designed for **Google Colab**.

```
1. Go to colab.research.google.com
2. Upload Walmart.ipynb
3. Upload Walmart.csv to your Google Drive
4. In Cell 0, update the file path:
      df = pd.read_csv("/content/drive/MyDrive/your_folder/Walmart.csv")
5. Runtime → Run all
6. The model saves as model_pro.pkl and downloads automatically
```

**Expected runtime:** ~3–5 minutes on Colab CPU — no GPU needed.

---

## Input Features

All 10 features the model expects at inference time, in exact order:

| # | Feature | Range | Notes |
|---|---|---|---|
| 1 | `Store` | 1 – 45 | Integer store identifier |
| 2 | `Holiday_Flag` | 0 or 1 | 1 = Super Bowl, Labour Day, Thanksgiving, or Christmas week |
| 3 | `Temperature` | -20 to 120 °F | Weekly average regional temperature |
| 4 | `Fuel_Price` | 1.0 – 6.5 | Regional fuel price per gallon |
| 5 | `CPI` | 100 – 260 | Consumer Price Index |
| 6 | `Unemployment` | 1.0 – 20.0 | Regional unemployment rate (%) |
| 7 | `Day` | 1 – 31 | Day of month — auto-derived from date in the app |
| 8 | `Month` | 1 – 12 | Month number — auto-derived from date in the app |
| 9 | `Year` | 2010 – 2013 | Calendar year — auto-derived from date in the app |
| 10 | `Week` | 1 – 52 | ISO week number — auto-derived from date in the app |

### Loading the model and predicting manually

```python
import joblib
import numpy as np

model = joblib.load("model_pro.pkl")

# Features must be in exact order as listed above
X = np.array([[
    1,      # Store
    0,      # Holiday_Flag
    65.0,   # Temperature (°F)
    3.50,   # Fuel_Price
    211.0,  # CPI
    7.8,    # Unemployment
    15,     # Day
    6,      # Month
    2012,   # Year
    24,     # Week (ISO)
]])

prediction = model.predict(X)
print(f"Predicted Weekly Sales: {prediction[0]:,.0f}")
```

---

## File Descriptions

| File | Description |
|---|---|
| `app.py` | Streamlit GUI — loads the model, accepts user inputs, displays predictions and analysis tabs |
| `Walmart.ipynb` | End-to-end training notebook — loading, EDA, Phase 1 baseline, Phase 2 XGBoost, visualisations, model export |
| `model_pro.pkl` | Serialised XGBoost model saved with `joblib.dump()` |
| `Walmart.csv` | Raw dataset — 6,435 weekly sales records across 45 stores (2010–2012) |
| `requirements.txt` | All Python package dependencies |
| `README.md` | Project documentation |

---

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.9+ |
| ML model | XGBoost (`XGBRegressor`) |
| Baseline model | scikit-learn `LinearRegression` |
| Data manipulation | pandas, numpy |
| Visualisation (notebook) | matplotlib, seaborn, plotly |
| Web app | Streamlit |
| Interactive charts | Plotly |
| Model serialisation | joblib |
| Training environment | Google Colab (CPU) |

---

## Authors

**Aditya Shukla**
