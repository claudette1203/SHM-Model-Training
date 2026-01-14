import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import joblib
import os

from preprocessing import clean_data
from sklearn.model_selection import train_test_split


def generate_all_visualizations():

    print("\n=== GENERATING VISUALIZATIONS ===")

    df = clean_data("BIT_AI_assignment_data.csv")
    X = df.drop(columns=["Sales Price"], errors="ignore")
    y = df["Sales Price"]

    X = X.drop(columns=["Sales ID"], errors="ignore")

    # Load trained models
    xgb_model = joblib.load("models/xgb_best_model.pkl")
    rf_model = joblib.load("models/rf_best_model.pkl")
    cb_model = joblib.load("models/cb_best_model.pkl")

    # Train-test split for reproducible evaluation
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Producing plots for XGBoost...")

    # ============= SHAP for XGBOOST ONLY =============
    preprocess = xgb_model.named_steps["preprocess"]
    booster = xgb_model.named_steps["xgb"]

    # OPTIONAL PERFORMANCE OPTIMIZATION:
    # For large datasets (e.g., 114MB / ~1M rows), computing SHAP on the full test set 
    # can take 30–90 minutes. Uncomment the line below to use a 3000-row sample instead,
    # which reduces SHAP runtime to under 2 minutes while preserving interpretability.
    X_test = X_test.sample(3000, random_state=42)

    X_test_transformed = preprocess.transform(X_test)

    explainer = shap.TreeExplainer(booster)
    shap_values = explainer.shap_values(X_test_transformed)

    feature_names = preprocess.get_feature_names_out()

    # SHAP Summary Plot
    shap.summary_plot(shap_values, X_test_transformed, feature_names=feature_names, show=False)
    plt.title("XGBoost - SHAP Summary Plot")
    plt.savefig("plots/xgb_shap_summary.png", bbox_inches="tight")
    plt.close()

    # SHAP Bar Plot
    shap.summary_plot(shap_values, X_test_transformed, feature_names=feature_names, plot_type="bar", show=False)
    plt.title("XGBoost - SHAP Feature Importance")
    plt.savefig("plots/xgb_shap_bar.png", bbox_inches="tight")
    plt.close()

    # SHAP Dependence Plot (Top 3 features)
    top3 = np.argsort(np.abs(shap_values).mean(axis=0))[-3:]

    for idx in top3:
        shap.dependence_plot(idx, shap_values, X_test_transformed,
                             feature_names=feature_names, show=False)
        plt.title(f"Dependence: {feature_names[idx]}")
        plt.savefig(f"plots/xgb_dependence_{feature_names[idx]}.png", bbox_inches="tight")
        plt.close()

    print("Producing plots for Random Forest...")

    # ============= FEATURE IMPORTANCE FOR RANDOM FOREST =============
    rf = rf_model.named_steps["rf"]
    importances = rf.feature_importances_

    rf_feature_names = preprocess.get_feature_names_out()

    sorted_idx = np.argsort(importances)[::-1][:20]
    plt.figure(figsize=(10, 6))
    plt.barh(np.array(rf_feature_names)[sorted_idx], importances[sorted_idx])
    plt.title("Random Forest - Top 20 Feature Importances")
    plt.gca().invert_yaxis()
    plt.savefig("plots/random_forest_feature_importance.png", bbox_inches="tight")
    plt.close()

    print("Producing plots for CatBoost...")

    # ============= FEATURE IMPORTANCE FOR CATBOOST =============
    cb = cb_model

    catboost_importance = cb.get_feature_importance(type="FeatureImportance")

    plt.figure(figsize=(10, 6))
    idx = np.argsort(catboost_importance)[-20:]
    plt.barh(X.columns[idx], np.array(catboost_importance)[idx])
    plt.title("CatBoost - Top 20 Feature Importances")
    plt.gca().invert_yaxis()
    plt.savefig("plots/catboost_feature_importance.png", bbox_inches="tight")
    plt.close()

    print("Producing generic comparison plots...")

    # Predictions for all three
    xgb_pred = xgb_model.predict(X_test)
    rf_pred = rf_model.predict(X_test)
    cb_pred = cb_model.predict(X_test)

    # Actual vs Predicted
    for name, pred, model in [
        ("xgb", xgb_pred, xgb_model),
        ("rf", rf_pred, rf_model),
        ("cb", cb_pred, cb_model)
    ]:
        plt.figure(figsize=(6, 6))
        plt.scatter(y_test, pred, s=10, alpha=0.4)
        plt.xlabel("Actual Price")
        plt.ylabel("Predicted Price")
        plt.title(f"{name.upper()} - Actual vs Predicted")
        plt.savefig(f"plots/{name}_actual_vs_pred.png", bbox_inches="tight")
        plt.close()

        # Residuals
        residuals = y_test - pred
        plt.figure(figsize=(6, 6))
        plt.scatter(pred, residuals, alpha=0.3)
        plt.axhline(0, color='red')
        plt.xlabel("Predicted Price")
        plt.ylabel("Residual")
        plt.title(f"{name.upper()} - Residual Plot")
        plt.savefig(f"plots/{name}_residuals.png", bbox_inches="tight")
        plt.close()

    print("\nAll plots generated into /plots")


if __name__ == "__main__":
    generate_all_visualizations()
