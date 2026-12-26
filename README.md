# Apartment Hunter — King County House Price Prediction

## Overview
Supervised Machine Learning project predicting residential property prices from the **King County House Sales** dataset (`data/kc_house_data.csv`). The project covers end-to-end exploratory data analysis, leakage-free feature engineering, multi-model benchmarking, hyperparameter tuning, feature importance analysis, and model serialization.

---

## Repository Structure

```text
.
├── data/
│   ├── kc_house_data.csv                  # Raw King County housing dataset
│   └── king_county_cleaned.csv            # Cleaned & feature-engineered dataset
├── notebooks/
│   ├── 1_data_exploration_and_cleaning.ipynb   # EDA, outlier handling, feature engineering & Boruta
│   └── 2_modeling_and_evaluation.ipynb         # Ridge, Random Forest, HistGradientBoosting & GridSearchCV
├── model/
│   ├── gradient_boosting_model.joblib     # Serialized champion model
│   └── zipcode_encoding.joblib            # Saved train-only target encoding map
└── power_bi/
    └── eda_pre_cleaned_data.pbix          # Interactive Power BI exploratory report
```

---

## Methodology & Data Leakage Prevention

- **Stratified Train/Test Split (`pd.qcut`)**: Continuous house prices are binned into quantiles before splitting so low-, mid-, and luxury-tier properties maintain identical proportions in train and test sets.
- **Target Log-Transformation (`np.log` / `np.exp`)**: Addresses the strong right-skewed distribution of real-estate prices.
- **Outlier-Resistant Scaling (`RobustScaler`)**: Applied to linear modeling (Ridge) using median and IQR to limit sensitivity to extreme luxury properties.
- **Leakage-Free Target Encoding (`zipcode`)**: Geographic zip codes are encoded using historical mean log-price computed strictly on the training split and persisted in `model/zipcode_encoding.joblib`.
- **Feature Selection (`Boruta`)**: Eliminates statistically noisy predictors against randomized shadow features.

---

## Model Benchmark Results

Evaluated on the hold-out test set (back-transformed to USD):

| Model | R² | MAE (USD) | RMSE (USD) |
|---|---:|---:|---:|
| RidgeCV (`alpha = 1.8738`, RobustScaler) | 0.8607 | $83,428 | $163,671 |
| Random Forest Regressor | 0.8935 | $68,559 | $126,865 |
| HistGradientBoosting Regressor (baseline) | 0.9071 | $64,383 | $123,200 |
| **HistGradientBoosting Regressor (GridSearchCV)** | **0.9085** | **$62,972** | **$119,209** |

**Best hyperparameters (`GridSearchCV`)**: `learning_rate=0.05`, `max_depth=None`, `max_iter=250`, `min_samples_leaf=50`.

---

## Tech Stack
- **Python 3** · `pandas`, `numpy`, `scikit-learn`, `boruta`, `joblib`, `matplotlib`, `seaborn`
- **Jupyter Notebook** & **Power BI**

---

## Setup & Execution

```bash
pip install -r requirements.txt
jupyter notebook
```

Run the notebooks in order:
1. `notebooks/1_data_exploration_and_cleaning.ipynb`
2. `notebooks/2_modeling_and_evaluation.ipynb`
