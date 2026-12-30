from flask import Flask, render_template, request, redirect, url_for, flash
import pandas as pd
from forecasting import prepare_sales_data, run_forecast

app = Flask(__name__)
app.secret_key = "sales-forecasting-demo-key"

DATA_PATH = "data/sample_sales.csv"

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        try:
            horizon = int(request.form.get("horizon", 30))
            model = request.form.get("model", "Random Forest")
            if not 1 <= horizon <= 90:
                raise ValueError("Forecast days must be between 1 and 90.")

            uploaded = request.files.get("sales_file")
            if uploaded and uploaded.filename:
                df = pd.read_csv(uploaded)
                source_name = uploaded.filename
            else:
                df = pd.read_csv(DATA_PATH)
                source_name = "Built-in sample dataset"

            result = run_forecast(df, horizon=horizon, model_name=model)
            result["source_name"] = source_name
        except Exception as exc:
            flash(str(exc), "error")

    return render_template("index.html", result=result)

@app.route("/health")
def health():
    return {"status": "ok"}

if __name__ == "__main__":
    app.run(debug=True)
