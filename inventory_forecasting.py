
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def render_inventory_forecast():

    st.header("🤖 XGBoost Inventory Demand Prediction")

    # Read the cleaned dataset
   from pathlib import Path
   import pandas as pd

   DATA_PATH = Path(__file__).resolve().parent / "output" / "cleaned_ecommerce.csv"
   df = pd.read_csv(DATA_PATH)

    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")

    df = df.dropna(subset=["order_date", "quantity", "product"])
    df = df[df["quantity"] > 0]

    if df.empty:
        st.warning("No valid sales data available.")
        return

    # Convert daily sales into weekly product demand
    df["week"] = (
        df["order_date"].dt.to_period("W-SUN").dt.start_time
    )

    weekly = (
        df.groupby(["week", "product"])["quantity"]
        .sum()
        .reset_index()
    )

    products = sorted(weekly["product"].unique())

    weeks = pd.date_range(
        weekly["week"].min(),
        weekly["week"].max(),
        freq="7D"
    )

    # Create a complete weekly series for every product
    full_index = pd.MultiIndex.from_product(
        [weeks, products],
        names=["week", "product"]
    )

    weekly = (
        weekly.set_index(["week", "product"])
        .reindex(full_index, fill_value=0)
        .reset_index()
    )

    # Create product codes
    product_codes = {
        product: i for i, product in enumerate(products)
    }

    weekly["product_code"] = weekly["product"].map(product_codes)

    # Create previous-week demand features
    weekly = weekly.sort_values(["product", "week"])

    for lag in [1, 2, 4]:
        weekly[f"lag_{lag}"] = (
            weekly.groupby("product")["quantity"].shift(lag)
        )

    weekly["rolling_mean_4"] = (
        weekly.groupby("product")["quantity"]
        .transform(lambda x: x.shift(1).rolling(4).mean())
    )

    weekly = weekly.dropna().copy()

    feature_columns = [
        "product_code",
        "lag_1",
        "lag_2",
        "lag_4",
        "rolling_mean_4"
    ]

    # Split by time: earlier weeks for training,
    # later weeks for testing
    unique_weeks = sorted(weekly["week"].unique())

    if len(unique_weeks) < 10:
        st.warning("Not enough weekly history to evaluate the model.")
        return

    split_position = int(len(unique_weeks) * 0.8)
    test_start = unique_weeks[split_position]

    train = weekly[weekly["week"] < test_start]
    test = weekly[weekly["week"] >= test_start].copy()

    if train.empty or test.empty:
        st.warning("Not enough data for training and testing.")
        return

    X_train = train[feature_columns]
    y_train = train["quantity"]

    X_test = test[feature_columns]
    y_test = test["quantity"]

    # Train XGBoost model
    model = XGBRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42
    )

    model.fit(X_train, y_train)

    # Predict demand
    predictions = np.maximum(model.predict(X_test), 0)

    # Evaluate model
    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    total_actual = y_test.sum()

    wape = (
        np.abs(y_test - predictions).sum() / total_actual * 100
        if total_actual > 0 else np.nan
    )

    forecast_score = (
        max(0, 100 - wape) if not np.isnan(wape) else np.nan
    )

    # Display evaluation metrics
    st.subheader("Model Performance")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Forecast Score", 
              f"{forecast_score:.2f}%" if not np.isnan(forecast_score) else "N/A")

    c2.metric("MAE", f"{mae:.2f}")

    c3.metric("RMSE", f"{rmse:.2f}")

    c4.metric("R² Score", f"{r2:.3f}")

    st.metric(
        "WAPE (Prediction Error)",
        f"{wape:.2f}%" if not np.isnan(wape) else "N/A"
    )

    st.caption(
        "Forecast Score = max(0, 100 − WAPE). "
        "This is a derived demand forecast score, not standard accuracy."
    )

    # Actual versus predicted demand
    test["actual_quantity"] = y_test.to_numpy()
    test["predicted_quantity"] = predictions

    comparison = test.groupby("week", as_index=False)[
        ["actual_quantity", "predicted_quantity"]
    ].sum()

    st.subheader("Actual vs Predicted Weekly Demand")

    fig = px.line(
        comparison,
        x="week",
        y=["actual_quantity", "predicted_quantity"],
        markers=True,
        labels={
            "week": "Week",
            "value": "Quantity",
            "variable": "Demand"
        },
        title="Actual Demand Compared with XGBoost Predictions"
    )

    st.plotly_chart(fig, use_container_width=True)

    # Product-level predictions
    st.subheader("Product-wise Demand Predictions")

    product_results = (
        test.groupby("product", as_index=False)[
            ["actual_quantity", "predicted_quantity"]
        ].sum()
    )

    st.dataframe(product_results, use_container_width=True)

    st.download_button(
        "Download Prediction Report",
        product_results.to_csv(index=False),
        file_name="xgboost_inventory_predictions.csv",
        mime="text/csv"
    )
