# House Price Prediction — Machine Learning Pipeline

## Overview
An end-to-end supervised Machine Learning regression pipeline designed to estimate residential property prices based on structural and location attributes such as total area (sq. ft.), bedrooms, bathrooms, number of stories, parking availability, main-road access, and city location tier.

## Key Features
- **Exploratory Data Analysis (EDA):** Automated summary statistics, schema verification, and missing-value checks.
- **Feature Engineering & Preprocessing:** Modular `ColumnTransformer` pipeline combining `StandardScaler` for numerical attributes and `OneHotEncoder` for categorical variables.
- **Model Comparison:** Trains and benchmarks **Linear Regression** and **Random Forest Regressor** models using MAE, RMSE, and $R^2$ metrics.
- **Inference Ready:** Includes sample property valuation inference.

## Tech Stack
- **Language:** Python 3
- **Libraries:** Pandas, NumPy, Scikit-Learn

## How to Run
```bash
pip install -r requirements.txt
python house_price_prediction.py
