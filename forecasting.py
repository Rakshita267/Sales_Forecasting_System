import base64
from io import BytesIO

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error


def prepare_sales_data(df):
    """Accept common date/sales column names and return daily sales."""
    if df is None or df.empty:
        raise ValueError("The uploaded CSV is empty.")

    lower = {str(c).strip().lower(): c for c in df.columns}
    date_col = next((lower[k] for k in ("date", "order_date", "sales_date") if k in lower), None)
    sales_col = next((lower[k] for k in ("units_sold", "sales", "quantity", "qty", "revenue") if k in lower), None)

    if date_col is None or sales_col is None:
        raise ValueError("CSV must contain a Date column and a Units_Sold (or Sales/Quantity) column.")

    data = df[[date_col, sales_col]].copy()
    data.columns = ["Date", "Sales"]
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data["Sales"] = pd.to_numeric(data["Sales"], errors="coerce")
    data = data.dropna().sort_values("Date")
    if data.empty:
        raise ValueError("No valid date and sales rows were found.")
    if (data["Sales"] < 0).any():
        raise ValueError("Sales values cannot be negative.")

    # Aggregate multiple product/store records into one daily total.
    daily = data.groupby("Date", as_index=True)["Sales"].sum().sort_index()
    daily = daily.resample("D").sum().fillna(0)
    if len(daily) < 20:
        raise ValueError("Please provide at least 20 days of historical sales data.")
    return daily


def _features(series):
    frame = pd.DataFrame({"y": series})
    for lag in (1, 2, 3, 7, 14):
        frame[f"lag_{lag}"] = frame["y"].shift(lag)
    frame["dayofweek"] = frame.index.dayofweek
    frame["day"] = frame.index.day
    frame["month"] = frame.index.month
    frame["dayofyear"] = frame.index.dayofyear
    return frame.dropna()


def _plot(history, forecast):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(history.index[-60:], history.iloc[-60:], label="Historical sales")
    ax.plot(forecast.index, forecast.values, marker="o", markersize=3, label="Forecast")
    ax.set_title("Sales Forecast")
    ax.set_xlabel("Date")
    ax.set_ylabel("Units sold")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=140)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def run_forecast(df, horizon=30, model_name="Random Forest"):
    sales = prepare_sales_data(df)
    features = _features(sales)
    if len(features) < 10:
        raise ValueError("Not enough data after creating time-series features.")

    split = max(int(len(features) * 0.8), 8)
    train, test = features.iloc[:split], features.iloc[split:]
    if test.empty:
        raise ValueError("Not enough rows for model evaluation.")

    if model_name == "Linear Regression":
        model = LinearRegression()
    else:
        model = RandomForestRegressor(n_estimators=250, random_state=42, min_samples_leaf=2)
    model.fit(train.drop(columns="y"), train["y"])
    test_pred = model.predict(test.drop(columns="y"))
    mae = float(mean_absolute_error(test["y"], test_pred))
    mse = float(mean_squared_error(test["y"], test_pred))
    rmse = float(np.sqrt(mse))

    # Refit on all available data and recursively forecast future days.
    model.fit(features.drop(columns="y"), features["y"])
    history = sales.copy()
    predictions = []
    for _ in range(horizon):
        next_date = history.index[-1] + pd.Timedelta(days=1)
        row = {}
        for lag in (1, 2, 3, 7, 14):
            row[f"lag_{lag}"] = float(history.iloc[-lag])
        row["dayofweek"] = next_date.dayofweek
        row["day"] = next_date.day
        row["month"] = next_date.month
        row["dayofyear"] = next_date.dayofyear
        value = max(0.0, float(model.predict(pd.DataFrame([row]))[0]))
        value = round(value, 2)
        predictions.append(value)
        history.loc[next_date] = value

    future_dates = pd.date_range(sales.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    forecast = pd.Series(predictions, index=future_dates, name="Predicted_Sales")
    return {
        "model_name": model_name,
        "history_days": len(sales),
        "total_historical_sales": round(float(sales.sum()), 2),
        "forecast_total": round(float(forecast.sum()), 2),
        "mae": round(mae, 2),
        "mse": round(mse, 2),
        "rmse": round(rmse, 2),
        "forecast_rows": [
            {"date": d.strftime("%d-%m-%Y"), "sales": round(float(v), 2)}
            for d, v in forecast.items()
        ],
        "chart": _plot(sales, forecast),
    }
