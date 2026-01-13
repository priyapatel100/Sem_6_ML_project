from flask import Flask, render_template, send_file, request, jsonify
import pandas as pd
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.ioff()
import seaborn as sns
from io import BytesIO
import pickle
import numpy as np
import json
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

app = Flask(__name__)

# ================= LOAD DATA =================
if os.path.exists("Heart_cardio.csv"):
    df = pd.read_csv("Heart_cardio.csv")
    if 'Unnamed: 0' in df.columns:
        df = df.drop('Unnamed: 0', axis=1)
    # Convert age_year to age in days if needed
    if 'age_year' in df.columns and 'age' not in df.columns: 
        df['age'] = (df['age_year'] * 365).astype(int)
else:
    df = pd.read_csv("cardio_train.csv", sep=";")
    if 'id' in df.columns:
        df = df.drop('id', axis=1)

# Features for graphs and metrics
feature_cols = ["age","gender","height","weight","ap_hi","ap_lo",
                "cholesterol","gluc","smoke","alco","active"]
X = df[feature_cols]
y = df["cardio"]

# Train/Test Split for proper evaluation
X_train, X_test, y_train, y_test = train_test_split(X.values, y.values, test_size=0.2, random_state=42)

# Load or train model using sklearn GradientBoostingClassifier
model_file = "model.pkl"
if os.path.exists(model_file):
    try:
        print("Loading existing model...")
        with open(model_file, "rb") as f:
            model = pickle.load(f)
        if hasattr(model, 'feature_importances_'):
            print("Gradient Boosting model loaded successfully!")
        else:
            raise AttributeError("Invalid model format")
    except:
        print("Invalid model format. Retraining...")
        if os.path.exists(model_file):
            os.remove(model_file)
        model = None

if not os.path.exists(model_file):
    print("Training new model (sklearn GradientBoostingClassifier)...")
    print("Optimizing for ~70% accuracy...")
    
    # Use sklearn GradientBoostingClassifier with optimized parameters
    model = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        min_samples_split=10,
        min_samples_leaf=5,
        subsample=0.8,
        random_state=42,
        verbose=1
    )
    
    # Train on training set
    model.fit(X_train, y_train)
    
    # Evaluate on test set
    y_pred_test = model.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred_test)
    print(f"\nTest Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
    
    # If accuracy is too low, retrain with stronger parameters
    if test_acc < 0.65:
        print("Accuracy below target. Retraining with adjusted parameters...")
        model = GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.1,
            max_depth=6,
            min_samples_split=8,
            min_samples_leaf=4,
            subsample=0.8,
            random_state=42,
            verbose=1
        )
        model.fit(X_train, y_train)
        y_pred_test = model.predict(X_test)
        test_acc = accuracy_score(y_test, y_pred_test)
        print(f"Retrained Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
    
    with open(model_file, "wb") as f:
        pickle.dump(model, f)
    print(f"Model trained and saved!")
    print(f"Feature importances: {dict(zip(feature_cols, model.feature_importances_))}")

# ================= UTILITIES =================
def plot_response():
    img = BytesIO()
    plt.tight_layout()
    plt.savefig(img, format="png", dpi=100, bbox_inches='tight')
    img.seek(0)
    plt.close("all")
    response = send_file(img, mimetype="image/png")
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response

def empty_image():
    """Returns a valid blank image to satisfy frontend"""
    plt.figure(figsize=(1, 1))
    plt.axis("off")
    return plot_response()

# ================= ROUTES =================
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.form.to_dict()
        
        # Convert age from years to days (if CSV uses days)
        age_years = float(data.get("age_year", 50))
        age_days = int(age_years * 365)
        
        # Build input array with exact feature column order matching training data
        input_array = np.array([[
            age_days,
            int(data.get("gender", 1)),
            float(data.get("height", 165)),
            float(data.get("weight", 70)),
            int(data.get("ap_hi", 120)),
            int(data.get("ap_lo", 80)),
            int(data.get("cholesterol", 1)),
            int(data.get("gluc", 1)),
            int(data.get("smoke", 0)),
            int(data.get("alco", 0)),
            int(data.get("active", 1))
        ]])

        prediction = model.predict(input_array)[0]
        proba = model.predict_proba(input_array)[0]

        result = {
            "prediction": int(prediction),
            "probability_no_disease": float(proba[0]),
            "probability_disease": float(proba[1]),
            "message": "High Risk of Cardiovascular Disease" if prediction == 1 else "Low Risk of Cardiovascular Disease"
        }

        return render_template("result.html", result=result)

    except Exception as e:
        print(f"Error in /predict: {e}")
        import traceback
        traceback.print_exc()
        return render_template("error.html", error=str(e))


@app.route("/metrics")
def metrics():
    return render_template("metrics.html")

@app.route("/api/metrics")
def api_metrics():
    try:
        # Calculate metrics on TEST set only (proper evaluation)
        y_pred_test = model.predict(X_test)
        y_proba_test = model.predict_proba(X_test)[:, 1]
        
        accuracy = accuracy_score(y_test, y_pred_test)
        precision = precision_score(y_test, y_pred_test)
        recall = recall_score(y_test, y_pred_test)
        f1 = f1_score(y_test, y_pred_test)
        roc_auc = roc_auc_score(y_test, y_proba_test)
        cm = confusion_matrix(y_test, y_pred_test)
        
        return jsonify({
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'roc_auc': float(roc_auc),
            'confusion_matrix': cm.tolist()
        })
    except Exception as e:
        print(f"Error in api_metrics: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route("/api/accuracy_table")
def accuracy_table():
    """API endpoint to return accuracy comparison table for all 6 models"""
    try:
        if os.path.exists("model_accuracy_results.json"):
            with open("model_accuracy_results.json", "r") as f:
                results = json.load(f)
            return jsonify({"success": True, "data": results})
        else:
            return jsonify({
                "success": False, 
                "message": "Accuracy results not found. Please run train_model.py first.",
                "data": []
            })
    except Exception as e:
        print(f"Error in accuracy_table: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e), "data": []}), 500

# ------------------- GRAPHS -------------------
# import matplotlib
# matplotlib.use("Agg") 

# from flask import Response
# import io

# def plot_response():
#     img = io.BytesIO()
#     plt.tight_layout()
#     plt.savefig(img, format="png")
#     plt.close()              # VERY IMPORTANT
#     img.seek(0)
#     return Response(img.getvalue(), mimetype="image/png")

# def empty_image():
#     img = io.BytesIO()
#     plt.figure(figsize=(2,2))
#     plt.text(0.5, 0.5, "No Data", ha="center")
#     plt.savefig(img, format="png")
#     plt.close()
#     img.seek(0)
#     return Response(img.getvalue(), mimetype="image/png")

# @app.route("/api/confusion_matrix")
# def confusion_matrix_plot():
#     try:
#         y_pred_test = model.predict(X_test)
#         cm = confusion_matrix(y_test, y_pred_test)

#         plt.figure(figsize=(6, 5))
#         sns.heatmap(
#             cm,
#             annot=True,
#             fmt="d",
#             cmap="Greens",
#             xticklabels=["No Disease", "Disease"],
#             yticklabels=["No Disease", "Disease"]
#         )
#         plt.xlabel("Predicted")
#         plt.ylabel("Actual")
#         plt.title("Confusion Matrix")

#         return plot_response()

#     except Exception as e:
#         print("Confusion Matrix Error:", e)
#         return empty_image()
        

# @app.route("/api/distribution_cardio")
# def cardio_distribution():
#     try:
#         plt.figure(figsize=(6, 5))
#         sns.countplot(
#             x=df["cardio"],
#             hue=None
#         )

#         plt.xticks([0, 1], ["Healthy", "Disease"])
#         plt.xlabel("Cardio Condition")
#         plt.ylabel("Count")
#         plt.title("Cardio Disease Distribution")

#         return plot_response()

#     except Exception as e:
#         print("Cardio Distribution Error:", e)
#         return empty_image()


# @app.route("/api/age_distribution")
# def age_distribution():
#     try:
#         age_years = df["age"] / 365.25   # correct conversion

#         plt.figure(figsize=(6, 5))
#         sns.histplot(age_years, bins=30, kde=True)

#         plt.xlabel("Age (Years)")
#         plt.ylabel("Count")
#         plt.title("Age Distribution")

#         return plot_response()

#     except Exception as e:
#         print("Age Distribution Error:", e)
#         return empty_image()


# ================= RUN =================
if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
