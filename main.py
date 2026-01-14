import pandas as pd
from preprocessing import clean_data
from train_xgboost_optuna import train_xgboost_optuna
from train_random_forest_optuna import train_random_forest_optuna
from train_catboost_optuna import train_catboost_optuna
from visualize import generate_all_visualizations

import joblib
import os

def ensure_dir():
    if not os.path.exists("plots"):
        os.makedirs("plots")
    if not os.path.exists("models"):
        os.makedirs("models")


def main():

    print("\n=== CLEANING DATA ===")
    df = clean_data("BIT_AI_assignment_data.csv")

    print("\n=== TRAINING XGBOOST (Optuna) ===")
    # xgb_model, xgb_rmse, xgb_params = train_xgboost_optuna(df)
    xgb_model, xgb_rmse, xgb_params = train_xgboost_optuna(df, n_trials=10)

    print("\n=== TRAINING RANDOM FOREST (Optuna) ===")
    # rf_model, rf_rmse, rf_params = train_random_forest_optuna(df)
    rf_model, rf_rmse, rf_params = train_random_forest_optuna(df, n_trials=10)

    print("\n=== TRAINING CATBOOST (Optuna) ===")
    # cb_model, cb_rmse, cb_params = train_catboost_optuna(df)
    cb_model, cb_rmse, cb_params = train_catboost_optuna(df, n_trials=10)
    
    ensure_dir()

    # Save all trained models
    joblib.dump(xgb_model, "models/xgb_best_model.pkl")
    joblib.dump(rf_model, "models/rf_best_model.pkl")
    joblib.dump(cb_model, "models/cb_best_model.pkl")

    print("\nModels saved successfully to disk.")

    generate_all_visualizations()

    print("\n=== ALL VISUALIZATIONS GENERATED ===")


if __name__ == "__main__":
    main()
