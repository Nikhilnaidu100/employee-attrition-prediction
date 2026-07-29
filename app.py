import matplotlib
matplotlib.use("Agg")   # Use a non-interactive backend for plotting

from flask import Flask, render_template, jsonify
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# -------------------------------
# Flask App Configuration
# -------------------------------
app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "HR_Analytics.csv")
PLOT_PATH = os.path.join(BASE_DIR, "static", "plots")

os.makedirs(PLOT_PATH, exist_ok=True)

# -------------------------------
# Load Dataset
# -------------------------------
df = pd.read_csv(DATA_PATH)

# -------------------------------
# Utility Functions
# -------------------------------
def save_plot(filename):
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_PATH, filename))
    plt.close()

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
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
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
        os.path.exists(os.path.join(PLOT_PATH, p)) for p in required_plots
    )


@app.route("/")
def index():
    return render_template("index.html")

@app.route("/generate-plots")
def generate_plots():
    generate_all_plots()
    return jsonify({"status": "EDA plots generated successfully"})

@app.route("/summary")
def dataset_summary():
    summary = {
        "Total Employees": int(df.shape[0]),
        "Total Features": int(df.shape[1]),
        "Attrition Count": int(df[df["Attrition"] == "Yes"].shape[0]),
        "Attrition Rate (%)": round(
            (df[df["Attrition"] == "Yes"].shape[0] / df.shape[0]) * 100, 2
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

# DASHBOARD ROUTE
@app.route("/dashboard")
def dashboard():
    if not plots_exist():
        generate_all_plots()

    summary = {
        "Total Employees": int(df.shape[0]),
        "Attrition Count": int(df[df["Attrition"] == "Yes"].shape[0]),
        "Attrition Rate (%)": round(
            (df[df["Attrition"] == "Yes"].shape[0] / df.shape[0]) * 100, 2
        )
    }
    return render_template("dashboard.html", summary=summary)

# -------------------------------
# MAIN
# -------------------------------
if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
