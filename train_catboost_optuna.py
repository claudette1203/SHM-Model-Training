import pandas as pd
import numpy as np
import optuna

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

from catboost import CatBoostRegressor



def objective_cb(trial, X_train, y_train, X_val, y_val, categorical_cols):

    params = {
        "iterations": trial.suggest_int("iterations", 600, 2000),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.10),
        "depth": trial.suggest_int("depth", 6, 12),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 15.0),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
        "random_strength": trial.suggest_float("random_strength", 0.5, 2.5),

        "loss_function": "RMSE",
        "eval_metric": "RMSE",
        "verbose": False,
        "random_state": 42
    }

    model = CatBoostRegressor(**params)

    model.fit(
        X_train, y_train,
        eval_set=(X_val, y_val),
        cat_features=categorical_cols,
        verbose=False
    )

    preds = model.predict(X_val)
    rmse = np.sqrt(mean_squared_error(y_val, preds))
    return rmse



def train_catboost_optuna(df, n_trials=40):

    X = df.drop(columns=["Sales Price"], errors="ignore")
    y = df["Sales Price"]

    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    study = optuna.create_study(direction="minimize")
    study.optimize(
        lambda trial: objective_cb(trial, X_train, y_train, X_val, y_val, categorical_cols),
        n_trials=n_trials
    )

    print("\nBest CatBoost Parameters:")
    print(study.best_params)

    print("\nBest CatBoost RMSE:")
    print(study.best_value)

    best_model = CatBoostRegressor(
        **study.best_params,
        loss_function="RMSE",
        eval_metric="RMSE",
        verbose=False,
        random_state=42
    )

    best_model.fit(
        X_train, y_train,
        eval_set=(X_val, y_val),
        cat_features=categorical_cols,
        verbose=False
    )

    return best_model, study.best_value, study.best_params



if __name__ == "__main__":
    from preprocessing import clean_data
    df = clean_data("BIT_AI_assignment_data.csv")
    model, rmse, params = train_catboost_optuna(df)
    print("\nTraining complete.")
    print(f"Final CatBoost RMSE: {rmse:.3f}")
