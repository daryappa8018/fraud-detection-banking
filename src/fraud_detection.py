"""
Fraud Detection in Banking
---------------------------
End-to-end pipeline: EDA -> Preprocessing -> Handling Class Imbalance (SMOTE)
-> Model Training (Logistic Regression, Random Forest, XGBoost) -> Evaluation

Dataset: Credit Card Fraud Detection (Kaggle)
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Place the downloaded `creditcard.csv` inside the `data/` folder before running.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, average_precision_score
)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "creditcard.csv")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42


def load_data(path=DATA_PATH):
    print(f"Loading dataset from: {path}")
    df = pd.read_csv(path)
    print(f"Shape: {df.shape}")
    return df


def run_eda(df):
    print("\n--- EDA ---")
    print(df["Class"].value_counts())
    fraud_pct = df["Class"].mean() * 100
    print(f"Fraud transactions: {fraud_pct:.4f}% of total")

    # Class imbalance plot
    plt.figure(figsize=(5, 4))
    sns.countplot(x="Class", data=df)
    plt.title("Class Distribution (0 = Genuine, 1 = Fraud)")
    plt.savefig(os.path.join(OUTPUT_DIR, "class_distribution.png"), bbox_inches="tight")
    plt.close()

    # Transaction amount by class
    plt.figure(figsize=(8, 4))
    sns.boxplot(x="Class", y="Amount", data=df, showfliers=False)
    plt.title("Transaction Amount by Class")
    plt.savefig(os.path.join(OUTPUT_DIR, "amount_by_class.png"), bbox_inches="tight")
    plt.close()

    # Correlation heatmap
    plt.figure(figsize=(12, 10))
    sns.heatmap(df.corr(), cmap="coolwarm", center=0)
    plt.title("Feature Correlation Heatmap")
    plt.savefig(os.path.join(OUTPUT_DIR, "correlation_heatmap.png"), bbox_inches="tight")
    plt.close()

    print(f"EDA plots saved to: {OUTPUT_DIR}")


def preprocess(df):
    df = df.copy()
    scaler = StandardScaler()
    df["Amount_scaled"] = scaler.fit_transform(df[["Amount"]])
    df["Time_scaled"] = scaler.fit_transform(df[["Time"]])
    df = df.drop(["Amount", "Time"], axis=1)

    X = df.drop("Class", axis=1)
    y = df["Class"]
    return X, y


def train_test_prep(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"\nTrain shape: {X_train.shape}, Test shape: {X_test.shape}")

    print("Before SMOTE:", y_train.value_counts().to_dict())
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    print("After SMOTE:", y_train_res.value_counts().to_dict())

    return X_train_res, X_test, y_train_res, y_test


def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print(f"\n--- {name} ---")
    print(classification_report(y_test, y_pred, digits=4))
    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)
    print(f"ROC-AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f}")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(4, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Genuine", "Fraud"], yticklabels=["Genuine", "Fraud"])
    plt.title(f"Confusion Matrix - {name}")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.savefig(os.path.join(OUTPUT_DIR, f"confusion_matrix_{name}.png"), bbox_inches="tight")
    plt.close()

    return {"model": name, "roc_auc": roc_auc, "pr_auc": pr_auc}


def plot_roc_comparison(results, X_test, y_test, models):
    plt.figure(figsize=(7, 6))
    for name, model in models.items():
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(y_test, y_proba):.3f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend()
    plt.savefig(os.path.join(OUTPUT_DIR, "roc_comparison.png"), bbox_inches="tight")
    plt.close()


def main():
    df = load_data()
    run_eda(df)

    X, y = preprocess(df)
    X_train, X_test, y_train, y_test = train_test_prep(X, y)

    models = {
        "Logistic_Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Random_Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
        "XGBoost": XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE),
    }

    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        results.append(evaluate_model(name, model, X_test, y_test))

    plot_roc_comparison(results, X_test, y_test, models)

    results_df = pd.DataFrame(results).sort_values("pr_auc", ascending=False)
    print("\n=== Final Model Comparison (sorted by PR-AUC) ===")
    print(results_df.to_string(index=False))
    results_df.to_csv(os.path.join(OUTPUT_DIR, "model_comparison.csv"), index=False)


if __name__ == "__main__":
    main()
