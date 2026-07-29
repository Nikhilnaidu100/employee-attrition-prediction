import matplotlib
matplotlib.use("Agg")   # Use a non-interactive backend for plotting

from flask import Flask, render_template, jsonify, request
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

# -------------------------------
# Flask App Configuration
# -------------------------------
app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "HR_Analytics.csv")
PLOT_PATH = os.path.join(BASE_DIR, "static", "plots")
MODEL_PATH = os.path.join(BASE_DIR, "models", "attrition_model.pkl")

os.makedirs(PLOT_PATH, exist_ok=True)

# -------------------------------
# Load Dataset
# -------------------------------
df = pd.read_csv(DATA_PATH)

# -------------------------------
# Prediction Configuration
# -------------------------------
TARGET_COLUMN = "Attrition"

FEATURE_COLUMNS = [
    col for col in df.columns
    if col != TARGET_COLUMN
]

# -------------------------------
# Utility Functions
# -------------------------------
def save_plot(filename):
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_PATH, filename))
    plt.close()

# -------------------------------
# MODEL LOADER
# -------------------------------
def load_model():
    """
    Loads trained model if available.
    If not found, dummy prediction will be used.
    """
    if os.path.exists(MODEL_PATH):
        try:
            return joblib.load(MODEL_PATH)
        except Exception as e:
            print("Model load error:", e)

    return None

# -------------------------------
# DUMMY PREDICTION
# -------------------------------
def dummy_predict(row):
    """
    Temporary prediction logic.

    Replace later with trained model.
    """

    try:
        if "MonthlyIncome" in row:

            income = float(row["MonthlyIncome"])

            if income < 5000:
                return "Yes"

        return "No"

    except:
        return "No"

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


# -------------------------------
# MANUAL PREDICTION PAGE
# -------------------------------
@app.route("/predict", methods=["GET", "POST"])
def predict():

    if request.method == "GET":

        return render_template(
            "predict.html",
            columns=FEATURE_COLUMNS
        )

    form_data = {}

    for col in FEATURE_COLUMNS:
        form_data[col] = request.form.get(col)

    model = load_model()

    if model:

        try:
            sample = pd.DataFrame([form_data])

            prediction = model.predict(sample)[0]

        except Exception as e:

            prediction = f"Model Error: {str(e)}"

    else:

        prediction = dummy_predict(form_data)

    return render_template(
        "predict.html",
        columns=FEATURE_COLUMNS,
        prediction=prediction
    )


# -------------------------------
# CSV PREDICTION
# -------------------------------
@app.route("/predict-csv", methods=["POST"])
def predict_csv():

    if "file" not in request.files:

        return jsonify({
            "error": "No file uploaded"
        })

    file = request.files["file"]

    if file.filename == "":

        return jsonify({
            "error": "No file selected"
        })

    try:

        upload_df = pd.read_csv(file)

        model = load_model()

        if model:

            upload_df["Prediction"] = model.predict(upload_df)

        else:

            upload_df["Prediction"] = upload_df.apply(
                lambda row: dummy_predict(row),
                axis=1
            )

        return upload_df.to_json(
            orient="records"
        )

    except Exception as e:

        return jsonify({
            "error": str(e)
        })


# -------------------------------
# SHOW DATASET COLUMNS
# -------------------------------
@app.route("/columns")
def columns():

    return jsonify({
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN
    })


# -------------------------------
# MODEL STATUS
# -------------------------------
@app.route("/model-status")
def model_status():

    if os.path.exists(MODEL_PATH):

        return jsonify({
            "status": "trained_model_loaded"
        })

    return jsonify({
        "status": "dummy_prediction_mode"
    })


# -------------------------------
# MAIN
# -------------------------------
if __name__ == "__main__":
    app.run(
        debug=True,
        use_reloader=False
    )