
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from xgboost import XGBRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


BASE_DIR = Path(__file__).resolve().parent

DATA_FILES = [
    BASE_DIR / "cleaned_ecommerce.csv",
    BASE_DIR / "output" / "cleaned_ecommerce.csv",
    BASE_DIR / "data" / "ecommerce.csv",
    BASE_DIR / "ecommerce.csv",
]


# --------------------------------------------------
# 1. LOAD DATASET
# --------------------------------------------------

def load_forecast_data():

    data_file = next(
        (p for p in DATA_FILES if p.exists()),
        None
    )

    if data_file is None:
        raise FileNotFoundError(
            "Dataset not found. Check data/ecommerce.csv"
        )

    df = pd.read_csv(data_file)

    required = ["order_date", "product", "quantity"]

    missing = [
        col for col in required if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df["order_date"] = pd.to_datetime(
        df["order_date"], errors="coerce"
    )

    df["quantity"] = pd.to_numeric(
        df["quantity"], errors="coerce"
    )

    df["product"] = (
        df["product"].astype("string").str.strip()
    )

    df = df.dropna(
        subset=["order_date", "quantity", "product"]
    )

    df = df[
        (df["quantity"] > 0) &
        (df["product"] != "")
    ].copy()

    if df.empty:
        raise ValueError("No valid sales records found.")

    return df, data_file


# --------------------------------------------------
# 2. WEEKLY PRODUCT DEMAND
# --------------------------------------------------

def prepare_weekly_data(df):

    df["week"] = (
        df["order_date"]
        .dt.to_period("W-SUN")
        .dt.start_time
    )

    weekly = (
        df.groupby(
            ["product", "week"],
            as_index=False
        )["quantity"]
        .sum()
        .rename(columns={"quantity": "demand"})
    )

    # Include zero-sales weeks for each product.
    weeks = pd.date_range(
        weekly["week"].min(),
        weekly["week"].max(),
        freq="7D"
    )

    products = sorted(weekly["product"].unique())

    index = pd.MultiIndex.from_product(
        [products, weeks],
        names=["product", "week"]
    )

    weekly = (
        weekly.set_index(["product", "week"])["demand"]
        .reindex(index, fill_value=0)
        .rename("demand")
        .reset_index()
        .sort_values(["product", "week"])
        .reset_index(drop=True)
    )

    return weekly


# --------------------------------------------------
# 3. FEATURE ENGINEERING
# --------------------------------------------------

def make_features(weekly):

    weekly = weekly.copy()

    grouped = weekly.groupby("product")["demand"]

    # Previous demand
    for lag in [1, 2, 4, 8]:
        weekly[f"lag_{lag}"] = (
            grouped.shift(lag)
        )

    # Rolling averages using past demand only
    weekly["rolling_mean_4"] = (
        weekly.groupby("product")["demand"]
        .transform(
            lambda x: x.shift(1).rolling(4).mean()
        )
    )

    weekly["rolling_mean_8"] = (
        weekly.groupby("product")["demand"]
        .transform(
            lambda x: x.shift(1).rolling(8).mean()
        )
    )

    weekly["rolling_std_4"] = (
        weekly.groupby("product")["demand"]
        .transform(
            lambda x: x.shift(1).rolling(4).std()
        )
    )

    # Seasonal features
    weekly["month"] = weekly["week"].dt.month

    weekly["quarter"] = (
        weekly["week"].dt.quarter
    )

    weekly["week_of_year"] = (
        weekly["week"].dt.isocalendar().week.astype(int)
    )

    weekly = weekly.replace(
        [np.inf, -np.inf], np.nan
    )

    weekly = weekly.dropna().reset_index(drop=True)

    return weekly


# --------------------------------------------------
# 4. ACCURACY METRICS
# --------------------------------------------------

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mae = mean_absolute_error(
        actual, predicted
    )

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    denominator = np.abs(actual).sum()

    if denominator > 0:
        wape = (
            np.abs(actual - predicted).sum()
            / denominator
        ) * 100
    else:
        wape = np.nan

    if len(actual) >= 2 and np.unique(actual).size > 1:
        r2 = r2_score(actual, predicted)
    else:
        r2 = np.nan

    forecast_score = (
        max(0, 100 - wape)
        if np.isfinite(wape)
        else np.nan
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "WAPE": wape,
        "Forecast Score": forecast_score
    }


# --------------------------------------------------
# 5. TRAIN XGBOOST AND TEST CHRONOLOGICALLY
# --------------------------------------------------

def train_forecast_model(weekly):

    unique_weeks = np.array(
        sorted(weekly["week"].unique())
    )

    if len(unique_weeks) < 14:
        raise ValueError(
            f"Only {len(unique_weeks)} usable weeks. "
            "At least 14 are required; 24 or more are recommended."
        )

    test_count = max(
        2,
        int(np.ceil(len(unique_weeks) * 0.20))
    )

    test_count = min(
        test_count,
        len(unique_weeks) - 12
    )

    split_week = unique_weeks[-test_count]

    train = weekly[
        weekly["week"] < split_week
    ].copy()

    test = weekly[
        weekly["week"] >= split_week
    ].copy()

    if train.empty or test.empty:
        raise ValueError("Invalid train/test split.")

    # Product encoding
    X_train = pd.get_dummies(
        train.drop(columns=["demand", "week"]),
        columns=["product"],
        dtype=float
    )

    X_test = pd.get_dummies(
        test.drop(columns=["demand", "week"]),
        columns=["product"],
        dtype=float
    )

    X_test = X_test.reindex(
        columns=X_train.columns,
        fill_value=0
    )

    y_train = train["demand"].astype(float)
    y_test = test["demand"].astype(float)

    # XGBoost model
    model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=500,
        learning_rate=0.025,
        max_depth=3,
        min_child_weight=3,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.05,
        reg_lambda=5,
        random_state=42,
        n_jobs=-1,
        tree_method="hist"
    )

    model.fit(X_train, y_train)

    xgb_prediction = np.maximum(
        0, model.predict(X_test)
    )

    # Previous-week baseline
    baseline_prediction = np.maximum(
        0, test["lag_1"].to_numpy()
    )

    xgb_metrics = calculate_metrics(
        y_test, xgb_prediction
    )

    baseline_metrics = calculate_metrics(
        y_test, baseline_prediction
    )

    # Choose the better model using unseen test WAPE.
    if (
        np.isfinite(baseline_metrics["WAPE"])
        and baseline_metrics["WAPE"] < xgb_metrics["WAPE"]
    ):
        final_prediction = baseline_prediction
        final_metrics = baseline_metrics
        model_name = "Previous-week baseline"
    else:
        final_prediction = xgb_prediction
        final_metrics = xgb_metrics
        model_name = "XGBoost"

    results = test[
        ["product", "week", "demand"]
    ].copy()

    results["prediction"] = final_prediction
    results["xgboost_prediction"] = xgb_prediction
    results["baseline_prediction"] = baseline_prediction

    results = results.rename(
        columns={"demand": "actual_demand"}
    )

    return (
        model,
        final_metrics,
        xgb_metrics,
        baseline_metrics,
        results,
        model_name,
        len(train),
        len(test),
        split_week
    )


# --------------------------------------------------
# 6. STREAMLIT FORECAST DASHBOARD
# --------------------------------------------------

def render_inventory_forecast():

    st.header(
        "🤖 XGBoost Inventory Demand Prediction"
    )

    st.caption(
        "Weekly product-level, one-week-ahead demand evaluation."
    )

    try:

        df, data_file = load_forecast_data()

        weekly = prepare_weekly_data(df)

        featured_data = make_features(weekly)

        (
            model,
            metrics,
            xgb_metrics,
            baseline_metrics,
            results,
            model_name,
            train_rows,
            test_rows,
            split_week
        ) = train_forecast_model(featured_data)

    except Exception as exc:

        st.error(f"Forecasting error: {exc}")
        return

    st.success(
        f"Forecast evaluation completed: {model_name}"
    )

    st.caption(
        f"Dataset: {data_file.name} | "
        f"Raw records: {len(df):,} | "
        f"Training rows: {train_rows:,} | "
        f"Test rows: {test_rows:,}"
    )

    st.caption(
        f"Test period starts: {pd.Timestamp(split_week).date()}"
    )

    # Performance cards
    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Forecast Score",
        f"{metrics['Forecast Score']:.2f}%"
        if np.isfinite(metrics["Forecast Score"])
        else "N/A"
    )

    c2.metric(
        "MAE",
        f"{metrics['MAE']:.3f}"
    )

    c3.metric(
        "RMSE",
        f"{metrics['RMSE']:.3f}"
    )

    c4.metric(
        "R² Score",
        f"{metrics['R2']:.3f}"
        if np.isfinite(metrics["R2"])
        else "N/A"
    )

    st.metric(
        "WAPE (Prediction Error)",
        f"{metrics['WAPE']:.2f}%"
        if np.isfinite(metrics["WAPE"])
        else "N/A"
    )

    # Compare models
    st.subheader("Model Performance Comparison")

    comparison = pd.DataFrame([
        {"Model": "XGBoost", **xgb_metrics},
        {
            "Model": "Previous-week baseline",
            **baseline_metrics
        }
    ])

    st.dataframe(
        comparison.round(3),
        use_container_width=True
    )

    st.info(
        f"Selected model: {model_name}. "
        "The selection is based on test-set WAPE."
    )

    # Actual vs predicted chart
    st.subheader("Actual vs Predicted Demand")

    chart_data = (
        results.groupby("week")[
            ["actual_demand", "prediction"]
        ]
        .sum()
        .sort_index()
    )

    st.line_chart(chart_data)

    # Detailed test predictions
    st.subheader("Test Set Prediction Details")

    st.dataframe(
        results.sort_values(
            ["week", "product"]
        ).round(3),
        use_container_width=True
    )

    # Download
    st.download_button(
        "Download Forecast Results",
        data=results.to_csv(index=False).encode("utf-8"),
        file_name="inventory_forecast_test_results.csv",
        mime="text/csv"
    )

    st.caption(
        "Forecast Score = max(0, 100 - WAPE). "
        "This is a WAPE-derived performance score, "
        "not classification accuracy."
    )

