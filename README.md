# BIRKINORS-P

[![Repo](https://img.shields.io/badge/GitHub-BIRKINORS-P-181717?logo=github)](https://github.com/sinhaarya04/BIRKINORS-P)

## Overview

A quantitative analysis framework for evaluating Hermès Birkin handbags as an alternative asset class, comparing performance against traditional equity markets.

## Features

- Source code under `src/`
- Data artifacts under `data/` (if present)

## Tech Stack

- Python

## Getting Started

### Prerequisites

- Git
- A recent runtime for the stack above (e.g., Python 3.10+ or Node 18+)

### Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Run / Usage

```bash
# See notebooks/scripts in this repo for entrypoints
```

## Project Structure

- `data/`
- `models/`
- `outputs/`
- `src/`
- `README.md`
- `requirements.txt`

## Roadmap

- [ ] Add clearer usage examples and expected outputs
- [ ] Add tests / CI (if applicable)
- [ ] Document data sources and assumptions (if applicable)

## License

No license file found in this repository.


---

## Notes / Original README

The content below is preserved from the previous README for reference.

# Birkin Fund – Luxus-Style Alternative Asset Strategy

A quantitative analysis framework for evaluating Hermès Birkin handbags as an alternative asset class, comparing performance against traditional equity markets.

## 🎯 Project Overview

This project transforms Birkin price data into a research-grade dataset and builds:

1. **ML Fair-Value Model** - Predicts fair value based on size, leather, region, and temporal features
2. **Birkin Index** - Tracks Birkin prices as an asset class (base year 2000)
3. **S&P 500 Comparison** - Calculates alpha and risk-adjusted returns vs equity markets

## 📁 Project Structure

```
birkin_fund/
├── data/               # CSVs & datasets
│   └── birkin_prices.csv
├── src/                # Core Python modules
│   ├── load_data.py         # Data loading
│   ├── preprocess.py        # Data cleaning
│   ├── features.py          # Feature engineering
│   ├── model_train.py       # ML model training
│   ├── birkin_index.py      # Index construction
│   ├── spx_compare.py       # S&P 500 comparison
│   └── utils.py             # Helper functions
├── models/             # Saved ML models
├── notebooks/          # Jupyter notebooks
│   └── exploratory.ipynb
├── outputs/           # Charts & predictions
├── requirements.txt   # Dependencies
└── README.md          # This file
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Load Birkin Dataset

```python
from src.load_data import load_birkin_data

df = load_birkin_data()
print(f"Loaded {len(df)} price records")
```

### 3. Train Fair-Value Model

```python
from src.model_train import train_fair_value_model, save_model
from src.preprocess import clean_data, filter_retail_prices
from src.features import create_all_features

# Prepare data
df = load_birkin_data()
df = clean_data(df)
df = filter_retail_prices(df)
df = create_all_features(df)

# Train model
model, metrics = train_fair_value_model(df)
save_model(model)
```

### 4. Create Birkin Index

```python
from src.birkin_index import create_birkin_index, plot_birkin_index

index_df = create_birkin_index(df, base_year=2000, base_value=100.0)
plot_birkin_index(index_df)
```

### 5. Compare vs S&P 500

```python
from src.spx_compare import fetch_sp500_data, create_sp500_index, plot_comparison, calculate_alpha

# Fetch S&P 500 data
sp500_data = fetch_sp500_data(start_date='2000-01-01')
sp500_index = create_sp500_index(sp500_data, base_year=2000)

# Compare
alpha_metrics = calculate_alpha(birkin_index, sp500_index)
plot_comparison(birkin_index, sp500_index)
```

## 📊 Dataset Features

The ML-ready dataset includes:

- **Temporal**: year, years_since_2000, decade
- **Product**: model_name, size_cm, leather_type, is_exotic, is_neutral_color
- **Geographic**: region, country_group
- **Pricing**: price_usd, price_usd_infl_adj (2025 dollars), price_type
- **Macro**: Placeholders for S&P500, VIX, currency rates, luxury indices

## 🔬 Key Analyses

### Fair Value Prediction
- LightGBM model trained on retail prices
- Features: size, leather, region, temporal trends, interactions
- Predicts inflation-adjusted fair value

### Birkin Index
- Normalized index (2000 = 100)
- Tracks aggregate Birkin price appreciation
- Calculates CAGR, volatility, Sharpe ratio

### Alpha Calculation
- Excess return vs S&P 500
- Risk-adjusted performance metrics
- Correlation analysis

## 📈 Output Files

Generated in `outputs/`:
- `birkin_index.png` - Birkin Index chart
- `birkin_vs_sp500.png` - Performance comparison
- `fair_value_model.pkl` - Trained ML model (in `models/`)

## 🛠️ Usage Examples

See individual module docstrings for detailed usage:

```python
# Load and clean
from src.load_data import load_birkin_data
from src.preprocess import clean_data, filter_retail_prices

# Feature engineering
from src.features import create_all_features

# Model training
from src.model_train import train_fair_value_model, predict_fair_value

# Index creation
from src.birkin_index import create_birkin_index, calculate_index_returns

# Market comparison
from src.spx_compare import fetch_sp500_data, calculate_alpha
```

## 📝 Notes

- Dataset uses inflation-adjusted prices (2025 dollars) for fair comparison
- Model trained on retail prices only (high-confidence data)
- S&P 500 data fetched from Yahoo Finance (requires internet)
- All outputs saved to `outputs/` directory

## 🔮 Future Enhancements

- Add resale market data
- Include Kelly/Constance models
- Macro feature integration (VIX, luxury indices)
- Portfolio optimization strategies
- Real-time price tracking
