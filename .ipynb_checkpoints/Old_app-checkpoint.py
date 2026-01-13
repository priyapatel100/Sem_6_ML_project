import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify, send_file
import pickle
import os
from io import BytesIO

# ML
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_curve, auc, roc_auc_score
)

# Visualization
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

app = Flask(__name__)
app.config["SECRET_KEY"] = "secret-key"

# ---------------- GLOBALS ----------------
model = None
X_test = y_test = y_pred = y_prob = None
df = None


# ---------------- SAFE LOADER ----------------
def ensure_loaded():
    global model, X_test, y_test, y_pred, y_prob, df

    if df is not None and model is not None:
        return

    # -------- Load data --------
    if os.path.exists("Heart_cardio.csv"):
        df = pd.read_csv("Heart_cardio.csv")
    else:
        df = pd.read_csv("cardio_train.csv", sep=";")
        df.drop("id", axis=1, inplace=True)
        df["age_year"] = (df["age"] / 365).astype(int)
        df.drop("age", axis=1, inplace=True)
        df["gender"] = df["gender"].map({1: 0, 2: 1})
        df["BMI"] = (df["weight"] / ((df["height"] / 100) ** 2)).round(2)
        df["pulse_pressure"] = df["ap_hi"] - df["ap_lo"]
        df.to_csv("Heart_cardio.csv", index=False)

    # 🔴 CRITICAL FIX
    df["cardio"] = df["cardio"].astype(int)

    X = df.drop("cardio", axis=1)
    y = df["cardio"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # -------- Model --------
    if os.path.exists("model.pkl"):
        model = pickle.load(open("model.pkl", "rb"))
    else:
        model = GradientBoostingClassifier(random_state=42)
        model.fit(X_train, y_train)
        pickle.dump(model, open("model.pkl", "wb"))

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]


# ---------------- ROUTES ----------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/metrics")
def metrics():
    return render_template("metrics.html")


@app.route("/api/metrics")
def api_metrics():
    ensure_loaded()

    return jsonify({
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist()
    })


# ---------------- PLOTS ----------------
@app.route("/api/confusion_matrix")
def plot_cm():
    ensure_loaded()
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    return plot_response()


@app.route("/api/distribution_cardio")
def distribution_cardio():
    ensure_loaded()
    plt.figure(figsize=(4, 4))
    sns.countplot(x="cardio", data=df, palette=["lightgreen", "coral"])
    plt.title("Cardio Disease Distribution")
    return plot_response()


@app.route("/api/age_distribution")
def age_distribution():
    ensure_loaded()
    plt.figure(figsize=(4, 4))
    sns.histplot(df["age"] / 365, bins=30)
    plt.title("Age Distribution")
    return plot_response()

@app.route("/api/bmi_distribution")
def bmi_distribution():
    ensure_loaded()
    bmi = df["weight"] / ((df["height"] / 100) ** 2)
    plt.figure(figsize=(4, 4))
    sns.histplot(bmi, bins=30)
    plt.title("BMI Distribution")
    return plot_response()


@app.route("/api/cholesterol_distribution")
def cholesterol_distribution():
    ensure_loaded()
    plt.figure(figsize=(4, 4))
    sns.countplot(x="cholesterol", data=df)
    plt.title("Cholesterol Distribution")
    return plot_response()

@app.route("/api/feature_importance")
def feature_importance():
    ensure_loaded()
    fi = pd.Series(model.feature_importances_, index=X_test.columns)
    plt.figure(figsize=(6, 4))
    fi.sort_values(ascending=False).head(10).plot(kind="barh")
    plt.title("Feature Importance")
    return plot_response()

# ---------------- HELPER ----------------
from io import BytesIO
from flask import send_file

def plot_response():
    img = BytesIO()
    plt.tight_layout()
    plt.savefig(img, format="png", dpi=100)
    img.seek(0)
    plt.close("all")
    return send_file(img, mimetype="image/png")


# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
