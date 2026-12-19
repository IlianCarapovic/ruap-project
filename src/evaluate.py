from sklearn.metrics import (mean_absolute_error, root_mean_squared_error,
                               roc_auc_score, f1_score, brier_score_loss)
import pandas as pd
from src import config


def regression_metrics(y_true, y_pred) -> dict:
    return {"mae": mean_absolute_error(y_true, y_pred),
            "rmse": root_mean_squared_error(y_true, y_pred)}


def classification_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    labels = (proba >= threshold).astype(int)  # hard labels only for F1
    return {"roc_auc": roc_auc_score(y_true, proba),
            "f1": f1_score(y_true, labels),
            "brier": brier_score_loss(y_true, proba)}


def add_result(rows: list, model: str, target: str, split: str, metrics: dict) -> None:
    rows.append({"model": model, "target": target, "split": split, **metrics})  # ** spreads metric keys into the row


def save_results(rows: list, name: str = "results.csv") -> None:
    df = pd.DataFrame(rows)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.RESULTS_DIR / name
    df.to_csv(path, index=False)
