"""Shared tuning + evaluation loop for all models.

Add a model to MODELS, then run from repo root:
    python -m src.train            # all models
    python -m src.train linear     # only the named ones
Results are merged into results/{temp,wind,rain}_results.csv.
"""
import sys

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor

from src import config, evaluate
from src.split import feature_columns, load_features, time_city_split

SEED = 42
N_SPLITS = 5

# task name -> (target column, kind)
TASKS = {"temp": ("target_temp_max", "regression"),
         "wind": ("target_wind_max", "regression"),
         "rain": ("target_rain", "classification")}
SCORING = {"regression": "neg_mean_absolute_error", "classification": "roc_auc"}

# model name -> task -> (estimator, param grid)
# Grid keys need the "model__" prefix (the estimator is a step in the Pipeline).
# Use a classifier with predict_proba for "rain" (e.g. LogisticRegression, not Ridge).
MODELS = {
    "linear": {
        "temp": (Ridge(), {"model__alpha": [0.1, 1, 10, 100]}),
        "wind": (Ridge(), {"model__alpha": [0.1, 1, 10, 100]}),
        "rain": (LogisticRegression(max_iter=1000, random_state=SEED),
                 {"model__C": [0.01, 0.1, 1, 10]}),
    },
    "knn": {
        "temp": (KNeighborsRegressor(), {"model__n_neighbors": [5, 15, 30]}),
        "wind": (KNeighborsRegressor(), {"model__n_neighbors": [5, 15, 30]}),
        "rain": (KNeighborsClassifier(), {"model__n_neighbors": [5, 15, 30]}),
    },
    "rf": {
        "temp": (RandomForestRegressor(n_estimators=100, random_state=SEED),
                 {"model__max_depth": [8, 16, None]}),
        "wind": (RandomForestRegressor(n_estimators=100, random_state=SEED),
                 {"model__max_depth": [8, 16, None]}),
        "rain": (RandomForestClassifier(n_estimators=100, random_state=SEED),
                 {"model__max_depth": [8, 16, None]}),
    },
    "gb": {
        "temp": (GradientBoostingRegressor(n_estimators=100, random_state=SEED),
                 {"model__learning_rate": [0.05, 0.1, 0.2]}),
        "wind": (GradientBoostingRegressor(n_estimators=100, random_state=SEED),
                 {"model__learning_rate": [0.05, 0.1, 0.2]}),
        "rain": (GradientBoostingClassifier(n_estimators=100, random_state=SEED),
                 {"model__learning_rate": [0.05, 0.1, 0.2]}),
    },
    "mlp": {
        "temp": (MLPRegressor(max_iter=500, random_state=SEED),
                 {"model__hidden_layer_sizes": [(32,), (64,), (64, 32)]}),
        "wind": (MLPRegressor(max_iter=1000, random_state=SEED),
                 {"model__hidden_layer_sizes": [(32,), (64,), (64, 32)]}),
        "rain": (MLPClassifier(max_iter=500, random_state=SEED),
                 {"model__hidden_layer_sizes": [(32,), (64,), (64, 32)]}),
    },
}


def tune(estimator, grid: dict, X: pd.DataFrame, y: pd.Series, kind: str) -> GridSearchCV:
    """Grid search with time-ordered CV on train only. Scaler is inside the Pipeline,
    so it is fit on the training fold only (no leakage)."""
    pipe = Pipeline([("scale", StandardScaler()), ("model", estimator)])
    search = GridSearchCV(pipe, grid, cv=TimeSeriesSplit(n_splits=N_SPLITS),
                          scoring=SCORING[kind], n_jobs=-1)
    return search.fit(X, y)


def predict(model, X: pd.DataFrame, kind: str):
    """Regression: values. Classification: P(rain)."""
    if kind == "classification":
        return model.predict_proba(X)[:, 1]
    return model.predict(X)


def score(kind: str, y_true, pred) -> dict:
    if kind == "classification":
        return evaluate.classification_metrics(y_true, pred)
    return evaluate.regression_metrics(y_true, pred)

def save_model(model: Pipeline, name: str, target: str) -> None:
    """Save a fitted pipeline containing the scaler and model."""
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    path = config.MODELS_DIR / f"{name}_{target}.joblib"

    joblib.dump(model, path, compress=3)

    print(f"Model saved: {path.name}")

def run_model(name: str, specs: dict, splits: dict, rows: list) -> None:
    """Tune on train, evaluate the best model on val and test, append rows."""
    train = splits["train"].sort_values("date")  # TimeSeriesSplit needs time order
    cols = feature_columns(train)
    for target, (y_col, kind) in TASKS.items():
        estimator, grid = specs[target]
        search = tune(estimator, grid, train[cols], train[y_col], kind)
        print(f"{name}/{target}: best {search.best_params_}")
        save_model(search.best_estimator_, name, target)
        for split_name in ("val", "test"):
            df = splits[split_name]
            metrics = score(kind, df[y_col], predict(search, df[cols], kind))
            metrics["best_params"] = str(search.best_params_)
            evaluate.add_result(rows, name, target, split_name, metrics)


def save_merged(rows: list) -> None:
    """Write one CSV per target, replacing old rows of the same models, keeping the rest
    (e.g. baselines)."""
    new = pd.DataFrame(rows)
    for target in TASKS:
        name = f"{target}_results.csv"
        part = new[new["target"] == target]
        path = config.RESULTS_DIR / name
        if path.exists():
            old = pd.read_csv(path)
            old = old[~old["model"].isin(part["model"].unique())]
            part = pd.concat([old, part], ignore_index=True)
        evaluate.save_results(part.to_dict("records"), name)


def main() -> None:
    names = sys.argv[1:] or list(MODELS)
    train, val, test = time_city_split(load_features())
    splits = {"train": train, "val": val, "test": test}
    rows = []
    for name in names:
        run_model(name, MODELS[name], splits, rows)
    save_merged(rows)


if __name__ == "__main__":
    main()
