import pandas as pd
import pickle
import numpy as np
import json
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

# Load dataset
import os
if os.path.exists("Heart_cardio.csv"):
    df = pd.read_csv("Heart_cardio.csv")
    if 'Unnamed: 0' in df.columns:
        df = df.drop('Unnamed: 0', axis=1)
    if 'age_year' in df.columns and 'age' not in df.columns:
        df['age'] = (df['age_year'] * 365).astype(int)
else:
    df = pd.read_csv("cardio_train.csv", sep=";")
    if 'id' in df.columns:
        df = df.drop('id', axis=1)

# Features for models
feature_cols = ["age", "gender", "height", "weight", "ap_hi", "ap_lo",
                "cholesterol", "gluc", "smoke", "alco", "active"]
X = df[feature_cols]
y = df["cardio"]

print("Dataset loaded successfully!")
print(f"Shape: {X.shape}")
print(f"Features: {feature_cols}")

# Initialize all 6 models
models = {
    "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
    "KNN": KNeighborsClassifier(n_neighbors=7),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "Naive Bayes": GaussianNB()
}

# Results dictionary to store all accuracies
results = {
    "model": [],
    "case_1_test_size_0_2": [],
    "case_1_test_size_0_3": [],
    "case_1_test_size_0_4": [],
    "case_2_cross_validation": [],
    "case_3_hyperparameter_tuning": []
}

print("\n" + "="*60)
print("EVALUATING ALL 6 MODELS")
print("="*60)

# ================= CASE 1: Different Test Sizes =================
print("\n[CASE 1] Testing with different train/test splits...")
test_sizes = [0.2, 0.3, 0.4]

for model_name, model in models.items():
    print(f"\nEvaluating {model_name}...")
    accuracies = []
    
    for test_size in test_sizes:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        accuracies.append(acc)
        print(f"  Test size {test_size}: Accuracy = {acc:.4f}")
    
    results["case_1_test_size_0_2"].append(accuracies[0])
    results["case_1_test_size_0_3"].append(accuracies[1])
    results["case_1_test_size_0_4"].append(accuracies[2])
    results["model"].append(model_name)

# ================= CASE 2: Cross Validation =================
print("\n" + "="*60)
print("[CASE 2] Performing Cross-Validation (5-fold)...")
print("="*60)

# Use a standard train/test split for cross-validation
X_train_cv, X_test_cv, y_train_cv, y_test_cv = train_test_split(
    X, y, test_size=0.2, random_state=42
)

for model_name, model in models.items():
    print(f"\nCross-validating {model_name}...")
    cv_scores = cross_val_score(model, X_train_cv, y_train_cv, cv=5, scoring='accuracy')
    cv_mean = cv_scores.mean()
    results["case_2_cross_validation"].append(cv_mean)
    print(f"  CV Mean Accuracy: {cv_mean:.4f} (+/- {cv_scores.std()*2:.4f})")

# ================= CASE 3: Hyperparameter Tuning =================
print("\n" + "="*60)
print("[CASE 3] Performing Hyperparameter Tuning...")
print("="*60)

# Define hyperparameter grids for each model
param_grids = {
    "Logistic Regression": {
        'C': [0.1, 1, 10],
        'penalty': ['l1', 'l2'],
        'solver': ['liblinear']
    },
    "KNN": {
        'n_neighbors': [3, 5, 7, 9, 11],
        'weights': ['uniform', 'distance']
    },
    "Decision Tree": {
        'max_depth': [3, 5, 7, 10, None],
        'min_samples_split': [2, 5, 10]
    },
    "Random Forest": {
        'n_estimators': [50, 100, 150],
        'max_depth': [5, 10, None],
        'min_samples_split': [2, 5]
    },
    "Gradient Boosting": {
        'n_estimators': [50, 100, 150],
        'learning_rate': [0.01, 0.1, 0.2],
        'max_depth': [3, 5, 7]
    },
    "Naive Bayes": {
        'var_smoothing': [1e-9, 1e-8, 1e-7, 1e-6]
    }
}

# Use a smaller subset for hyperparameter tuning to speed up (optional)
# For full dataset, this might take time
X_train_tune, X_test_tune, y_train_tune, y_test_tune = train_test_split(
    X, y, test_size=0.2, random_state=42
)

for model_name, model in models.items():
    print(f"\nTuning hyperparameters for {model_name}...")
    try:
        param_grid = param_grids[model_name]
        grid_search = GridSearchCV(
            model, 
            param_grid, 
            cv=3,  # Using 3-fold CV for faster tuning
            scoring='accuracy',
            n_jobs=-1,
            verbose=0
        )
        grid_search.fit(X_train_tune, y_train_tune)
        best_acc = grid_search.best_score_
        results["case_3_hyperparameter_tuning"].append(best_acc)
        print(f"  Best CV Accuracy: {best_acc:.4f}")
        print(f"  Best Parameters: {grid_search.best_params_}")
    except Exception as e:
        print(f"  Error in hyperparameter tuning: {e}")
        # Fallback to default model accuracy
        model.fit(X_train_tune, y_train_tune)
        y_pred = model.predict(X_test_tune)
        fallback_acc = accuracy_score(y_test_tune, y_pred)
        results["case_3_hyperparameter_tuning"].append(fallback_acc)
        print(f"  Using default model accuracy: {fallback_acc:.4f}")

# ================= CREATE RESULTS TABLE =================
print("\n" + "="*60)
print("RESULTS SUMMARY")
print("="*60)

results_df = pd.DataFrame(results)
print("\n", results_df.to_string(index=False))

# Round values for better display
for col in results_df.columns:
    if col != "model":
        results_df[col] = results_df[col].round(4)

# Save results to JSON for Flask app
results_dict = results_df.to_dict('records')
with open("model_accuracy_results.json", "w") as f:
    json.dump(results_dict, f, indent=2)

print("\n" + "="*60)
print("Results saved to 'model_accuracy_results.json'")
print("="*60)

# Also save as CSV for easy viewing
results_df.to_csv("model_accuracy_results.csv", index=False)
print("Results also saved to 'model_accuracy_results.csv'")

# Train and save the best model (Gradient Boosting) for the Flask app
print("\n" + "="*60)
print("Training final Gradient Boosting model for Flask app...")
print("="*60)

X_train_final, X_test_final, y_train_final, y_test_final = train_test_split(
    X, y, test_size=0.2, random_state=42
)

final_model = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    min_samples_split=10,
    min_samples_leaf=5,
    subsample=0.8,
    random_state=42
)

final_model.fit(X_train_final, y_train_final)
y_pred_final = final_model.predict(X_test_final)
final_acc = accuracy_score(y_test_final, y_pred_final)

print(f"Final model accuracy: {final_acc:.4f} ({final_acc*100:.2f}%)")

with open("model.pkl", "wb") as f:
    pickle.dump(final_model, f)

print("Model saved to 'model.pkl'")
print("\nAll tasks completed successfully!")
