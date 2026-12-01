import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def load_and_explore_data(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    print("--- Dataset Overview ---")
    print(f"Shape: {df.shape}")
    print(f"Missing Values:\n{df.isnull().sum()}\n")
    print("--- Summary Statistics ---")
    print(df.describe(), "\n")
    return df


def build_preprocessing_pipeline(numeric_features, categorical_features):
    numeric_transformer = Pipeline(steps=[
        ("scaler", StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore"))
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )


def evaluate_model(name: str, model, X_test, y_test):
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)
    print(f"=== {name} Evaluation ===")
    print(f"MAE  : {mae:.2f} Lakhs")
    print(f"RMSE : {rmse:.2f} Lakhs")
    print(f"R2   : {r2:.4f}\n")


def main():
    df = load_and_explore_data("housing_data.csv")

    X = df.drop("price_lakhs", axis=1)
    y = df["price_lakhs"]

    numeric_features = ["area_sqft", "bedrooms", "bathrooms", "stories", "parking"]
    categorical_features = ["mainroad", "location_tier"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    preprocessor = build_preprocessing_pipeline(numeric_features, categorical_features)

    # 1. Linear Regression Pipeline
    lr_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ])
    lr_pipeline.fit(X_train, y_train)
    evaluate_model("Linear Regression", lr_pipeline, X_test, y_test)

    # 2. Random Forest Regressor Pipeline
    rf_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(n_estimators=100, random_state=42))
    ])
    rf_pipeline.fit(X_train, y_train)
    evaluate_model("Random Forest Regressor", rf_pipeline, X_test, y_test)

    # Sample Property Price Prediction
    sample_property = pd.DataFrame([{
        "area_sqft": 1700,
        "bedrooms": 3,
        "bathrooms": 2,
        "stories": 2,
        "mainroad": "yes",
        "parking": 2,
        "location_tier": "Tier-1"
    }])
    predicted_price = lr_pipeline.predict(sample_property)[0]
    print(f"Predicted Price for Sample 3BHK (1700 sq.ft, Tier-1): ₹{predicted_price:.2f} Lakhs")


if __name__ == "__main__":
    main()