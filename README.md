# Sales Forecasting System using Machine Learning

A beginner-friendly Flask web application that forecasts daily sales from historical CSV data.

## Features
- Upload a historical sales CSV or use the included sample dataset.
- Forecast the next 1–90 days.
- Select Random Forest or Linear Regression.
- View a historical-versus-forecast graph.
- View MAE, MSE and RMSE evaluation metrics.
- View predicted sales for each future date.

## Required CSV columns
The file must contain:
- `Date`
- `Units_Sold`

The application also accepts `Sales`, `Quantity`, `Qty` or `Revenue` as the sales column. If there are multiple rows for one date (for example, different products or stores), values are added to get the daily total. Missing dates are filled with zero sales.

Example:

```csv
Date,Product_ID,Store_ID,Units_Sold,Revenue,Promotion,Holiday
2025-01-01,P01,S01,25,2500,0,0
2025-01-02,P01,S01,28,2800,1,0
```

## Run on Windows (VS Code / PowerShell)

1. Install Python 3.10 or newer.
2. Extract the ZIP file.
3. Open the extracted `Sales_Forecasting_System` folder in VS Code.
4. Open Terminal > New Terminal.
5. Create a virtual environment:

```powershell
py -m venv venv
```

6. Activate it:

```powershell
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run this once in the current terminal and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

7. Install packages:

```powershell
python -m pip install -r requirements.txt
```

8. Start the application:

```powershell
python app.py
```

9. Open this address in your browser:

`http://127.0.0.1:5000`

## How to use
- Leave the CSV upload empty to use `data/sample_sales.csv`.
- Or upload your own CSV containing Date and Units_Sold.
- Select a model and forecast duration, then click **Generate forecast**.

## Project structure

```text
Sales_Forecasting_System/
├── app.py
├── forecasting.py
├── requirements.txt
├── Procfile
├── README.md
├── data/
│   └── sample_sales.csv
├── templates/
│   └── index.html
└── static/
    └── style.css
```

## Model notes
The application creates lag and calendar features and trains a regression model using a chronological 80/20 train-test split. It reports MAE, MSE and RMSE on the test section. It then refits the selected model on all available observations and predicts future days recursively.

This is an educational prototype. Forecast quality depends on data quality and history length. The included sample data is synthetic and must not be treated as real business data. Promotion, holiday, product and store columns are accepted in the CSV but are not yet used as model inputs.

## Deployment
A `Procfile` is included for platforms that support Python web services and Gunicorn. Set the build command to:

`pip install -r requirements.txt`

Set the start command to:

`gunicorn app:app`
