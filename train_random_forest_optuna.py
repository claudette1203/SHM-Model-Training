import pandas as pd
import numpy as np
import optuna

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import RandomForestRegressor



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



def objective_rf(trial, X_train, y_train, X_val, y_val, preprocessor):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 300, 1500),
        "max_depth": trial.suggest_int("max_depth", 8, 40),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
    }

    model = RandomForestRegressor(
        **params,
        n_jobs=-1,
        random_state=42
    )

    pipeline = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("rf", model)
    ])

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_val)

    rmse = np.sqrt(mean_squared_error(y_val, preds))
    return rmse



def train_random_forest_optuna(df, n_trials=40):

    X = df.drop(columns=["Sales Price"], errors="ignore")
    y = df["Sales Price"]

    preprocessor, _, _ = build_preprocessor(X)

    # Split for Optuna tuning
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    study = optuna.create_study(direction="minimize")
    study.optimize(
        lambda trial: objective_rf(trial, X_train, y_train, X_val, y_val, preprocessor),
        n_trials=n_trials
    )

    print("\nBest RF Parameters:")
    print(study.best_params)

    print("\nBest RF RMSE:")
    print(study.best_value)

    # Train final model with best params
    best_model = RandomForestRegressor(
        **study.best_params,
        n_jobs=-1,
        random_state=42
    )

    final_pipeline = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("rf", best_model)
    ])

    final_pipeline.fit(X_train, y_train)

    return final_pipeline, study.best_value, study.best_params



if __name__ == "__main__":
    from preprocessing import clean_data
    df = clean_data("BIT_AI_assignment_data.csv")
    model, rmse, params = train_random_forest_optuna(df)
    print("\nTraining complete.")
    print(f"Final RF RMSE: {rmse:.3f}")
