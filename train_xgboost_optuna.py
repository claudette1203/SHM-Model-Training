import pandas as pd
import numpy as np
import optuna

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error

from xgboost import XGBRegressor


def build_preprocessor(X):
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical",
             OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
             categorical_cols),
            ("numeric", "passthrough", numeric_cols)
        ]
    )

    return preprocessor, numeric_cols, categorical_cols



def objective(trial, X_train, y_train, X_val, y_val, preprocessor):
    params = {
        "objective": "reg:squarederror",
        "tree_method": "hist",

        # Trial-suggested parameters
        "n_estimators": trial.suggest_int("n_estimators", 400, 1600),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.10),
        "max_depth": trial.suggest_int("max_depth", 5, 12),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "gamma": trial.suggest_float("gamma", 0.0, 0.4),
        "subsample": trial.suggest_float("subsample", 0.5, 0.95),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.95),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 5.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 1.0),

        "random_state": 42
    }

    model = XGBRegressor(**params)

    pipeline = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("xgb", model)
    ])

    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_val)
    rmse = np.sqrt(mean_squared_error(y_val, preds))

    return rmse



def train_xgboost_optuna(df, n_trials=40):

    X = df.drop(columns=["Sales Price"], errors="ignore")
    y = df["Sales Price"]

    # Build a simple preprocessor that ordinal-encodes categoricals and
    # passes numeric columns through unchanged.
    preprocessor, _, _ = build_preprocessor(X)

    # Train/Validation split for tuning
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    study = optuna.create_study(direction="minimize")
    study.optimize(
        lambda trial: objective(trial, X_train, y_train, X_val, y_val, preprocessor),
        n_trials=n_trials
    )

    print("\nBest Parameters Found:")
    print(study.best_params)

    print("\nBest RMSE Achieved:")
    print(study.best_value)

    # Train final model with best params
    best_model = XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        random_state=42,
        **study.best_params
    )

    final_pipeline = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("xgb", best_model)
    ])

    final_pipeline.fit(X_train, y_train)

    return final_pipeline, study.best_value, study.best_params



if __name__ == "__main__":
    from preprocessing import clean_data
    df = clean_data("BIT_AI_assignment_data.csv")
    model, rmse, params = train_xgboost_optuna(df)
    print("\nTraining complete.")
    print(f"Final RMSE: {rmse:.3f}")
