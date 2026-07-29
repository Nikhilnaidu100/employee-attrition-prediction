import matplotlib
matplotlib.use("Agg")

from flask import Flask, render_template, jsonify, request
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
import joblib

from tensorflow.keras.models import load_model

# ----------------------------------------------------
# Flask App Configuration
# ----------------------------------------------------
app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "data", "HR_Analytics.csv")
PLOT_PATH = os.path.join(BASE_DIR, "static", "plots")

MODEL_PATH = os.path.join(BASE_DIR, "models", "ann_model.h5")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.pkl")
FEATURE_PATH = os.path.join(BASE_DIR, "models", "feature_columns.pkl")

os.makedirs(PLOT_PATH, exist_ok=True)

# ----------------------------------------------------
# Load Dataset
# ----------------------------------------------------
df = pd.read_csv(DATA_PATH)

TARGET_COLUMN = "Attrition"

FEATURE_COLUMNS = [
    col for col in df.columns
    if col != TARGET_COLUMN
]

# ----------------------------------------------------
# Utility Function
# ----------------------------------------------------
def save_plot(filename):
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_PATH, filename))
    plt.close()

# ----------------------------------------------------
# Load ANN Model
# ----------------------------------------------------
ann_model = None
scaler = None
trained_columns = None

try:

    ann_model = load_model(MODEL_PATH)

    scaler = joblib.load(SCALER_PATH)

    trained_columns = joblib.load(FEATURE_PATH)

    print("ANN Model Loaded Successfully")

except Exception as e:

    print("Error loading ANN model:", e)

# ----------------------------------------------------
# MANUAL PREDICTION
# ----------------------------------------------------
@app.route("/predict", methods=["GET", "POST"])
def predict():

    if request.method == "GET":

        return render_template(
            "predict.html",
            columns=FEATURE_COLUMNS
        )

    try:

        form_data = {}

        for col in FEATURE_COLUMNS:

            value = request.form.get(col)

            form_data[col] = value
        
        if ann_model is None or scaler is None or trained_columns is None:

            return render_template(
                "predict.html",
                columns=FEATURE_COLUMNS,
                prediction="Model not loaded correctly."
            )
        
        sample = pd.DataFrame([form_data])

        prediction = ann_predict(sample)[0]

        return render_template(
            "predict.html",
            columns=FEATURE_COLUMNS,
            prediction=prediction
        )

    except Exception as e:

        return render_template(
            "predict.html",
            columns=FEATURE_COLUMNS,
            prediction=f"Prediction Error : {str(e)}"
        )
        
# ----------------------------------------------------
# CSV PREDICTION
# ----------------------------------------------------
@app.route("/predict-csv", methods=["POST"])
def predict_csv():

    if "file" not in request.files:
        return render_template(
            "predict.html",
            columns=FEATURE_COLUMNS,
            csv_error="No file uploaded."
        )

    file = request.files["file"]

    if file.filename == "":
        return render_template(
            "predict.html",
            columns=FEATURE_COLUMNS,
            csv_error="No file selected."
        )

    try:

        upload_df = pd.read_csv(file)

        upload_df["Prediction"] = ann_predict(upload_df)

        table = upload_df.to_dict(orient="records")

        return render_template(
            "predict.html",
            columns=FEATURE_COLUMNS,
            csv_predictions=table
        )

    except Exception as e:

        return render_template(
            "predict.html",
            columns=FEATURE_COLUMNS,
            csv_error=str(e)
        )

# ----------------------------------------------------
# PREPROCESS INPUT
# ----------------------------------------------------
def preprocess_input(input_df):

    input_df = input_df.copy()

    # Convert numeric columns
    for col in input_df.columns:

        if col in FEATURE_COLUMNS:

            try:
                input_df[col] = pd.to_numeric(
                    input_df[col],
                    errors="coerce"
                ).fillna(0)
            except:
                pass

    # One-hot encoding
    input_df = pd.get_dummies(
        input_df,
        drop_first=True
    )

    # Add missing columns
    for col in trained_columns:

        if col not in input_df.columns:
            input_df[col] = 0

    # Keep only training columns
    input_df = input_df.reindex(
        columns=trained_columns,
        fill_value=0
    )

    # Scale
    input_scaled = scaler.transform(input_df)

    return input_scaled

# ----------------------------------------------------
# ANN PREDICTION
# ----------------------------------------------------
def ann_predict(input_df):

    processed = preprocess_input(input_df)

    probabilities = ann_model.predict(
        processed,
        verbose=0
    )

    predictions = (
        probabilities >= 0.5
    ).astype(int).flatten()

    labels = []

    for pred in predictions:

        if pred == 1:
            labels.append("Yes")
        else:
            labels.append("No")

    return labels
# -------------------------------
# EDA FUNCTIONS
# -------------------------------
def attrition_by_department():
    plt.figure(figsize=(8, 5))
    sns.countplot(x="Department", hue="Attrition", data=df)
    plt.title("Employee Attrition by Department")
    save_plot("attrition_by_department.png")


def attrition_by_gender():
    plt.figure(figsize=(6, 5))
    sns.countplot(x="Gender", hue="Attrition", data=df)
    plt.title("Attrition by Gender")
    save_plot("attrition_by_gender.png")


def attrition_by_age():
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x="Age", hue="Attrition", bins=20, kde=True)
    plt.title("Age Distribution vs Attrition")
    save_plot("attrition_by_age.png")


def attrition_by_income():
    plt.figure(figsize=(8, 5))
    sns.boxplot(x="Attrition", y="MonthlyIncome", data=df)
    plt.title("Monthly Income vs Attrition")
    save_plot("attrition_by_income.png")


def correlation_heatmap():
    numeric_df = df.select_dtypes(include=["int64", "float64"])

    plt.figure(figsize=(12, 8))

    sns.heatmap(
        numeric_df.corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )

    plt.title("Correlation Heatmap")

    save_plot("correlation_heatmap.png")


# -------------------------------
# Generate All Plots
# -------------------------------
def generate_all_plots():
    attrition_by_department()
    attrition_by_gender()
    attrition_by_age()
    attrition_by_income()
    correlation_heatmap()


# -------------------------------
# ROUTES
# -------------------------------
def plots_exist():
    required_plots = [
        "attrition_by_department.png",
        "attrition_by_gender.png",
        "attrition_by_age.png",
        "attrition_by_income.png",
        "correlation_heatmap.png"
    ]

    return all(
        os.path.exists(os.path.join(PLOT_PATH, p))
        for p in required_plots
    )


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/generate-plots")
def generate_plots():
    generate_all_plots()

    return jsonify({
        "status": "EDA plots generated successfully"
    })


@app.route("/summary")
def dataset_summary():

    summary = {
        "Total Employees": int(df.shape[0]),
        "Total Features": int(df.shape[1]),
        "Attrition Count": int(
            df[df["Attrition"] == "Yes"].shape[0]
        ),
        "Attrition Rate (%)": round(
            (
                df[df["Attrition"] == "Yes"].shape[0]
                / df.shape[0]
            ) * 100,
            2
        )
    }

    return jsonify(summary)


@app.route("/department-attrition")
def department_attrition():

    data = (
        df.groupby(["Department", "Attrition"])
        .size()
        .unstack(fill_value=0)
        .to_dict()
    )

    return jsonify(data)


# -------------------------------
# DASHBOARD ROUTE
# -------------------------------
@app.route("/dashboard")
def dashboard():

    if not plots_exist():
        generate_all_plots()

    summary = {
        "Total Employees": int(df.shape[0]),
        "Attrition Count": int(
            df[df["Attrition"] == "Yes"].shape[0]
        ),
        "Attrition Rate (%)": round(
            (
                df[df["Attrition"] == "Yes"].shape[0]
                / df.shape[0]
            ) * 100,
            2
        )
    }

    return render_template(
        "dashboard.html",
        summary=summary
    )
@app.route("/columns")
def columns():

    return jsonify({
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN
    })

@app.route("/model-status")
def model_status():

    if ann_model is not None:

        return jsonify({
            "status": "ANN model loaded"
        })

    return jsonify({
        "status": "ANN model not loaded"
    })

# -------------------------------
# MAIN
# -------------------------------
if __name__ == "__main__":
    app.run(
        debug=True,
        use_reloader=False
    )
