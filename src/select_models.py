"""Select the best models based on validation scores."""
import json
import shutil

import joblib
import pandas as pd

from src import config, evaluate
from src.train import MODELS
from src.split import load_features, time_city_split, feature_columns
from src.rain_balance import find_best_threshold


METRICS = {
    "temp": "mae",
    "wind": "mae",
    "rain": "roc_auc",
}


def select_best(target: str) -> tuple[str, float]:
    """Select the best trained model using validation metrics."""
    metric = METRICS[target]

    path = config.RESULTS_DIR / f"{target}_results.csv"
    results = pd.read_csv(path)

    val = results.loc[results["split"] == "val"]

    scores = val.set_index("model")[metric]

    if not scores.index.is_unique:
        raise ValueError(f"Duplicate validation scores for {target}")

    scores = scores.reindex(list(MODELS))

    if scores.isna().any():
        raise ValueError(f"Missing validation scores for {target}")

    if metric == "mae":
        name = scores.idxmin()
    else:
        name = scores.idxmax()

    return name, float(scores[name])

def save_best_model(name: str, target: str) -> None:
    """Copy the selected pipeline to its final service filename."""
    source = config.MODELS_DIR / f"{name}_{target}.joblib"
    destination = config.MODELS_DIR / f"{target}.joblib"

    if not source.is_file():
        raise FileNotFoundError(f"Model not found: {source}")

    shutil.copy2(source, destination)

    print(f"Saved: {source.name} -> {destination.name}")

def save_rain_threshold(name: str) -> None:
    """Optimize the rain decision threshold on validation data."""
    train, val, _ = time_city_split(load_features())
    cols = feature_columns(train)

    model = joblib.load(config.MODELS_DIR / "rain.joblib")

    proba = model.predict_proba(val[cols])[:, 1]

    default_metrics = evaluate.classification_metrics(
        val["target_rain"], proba
    )

    best_threshold, best_f1 = find_best_threshold(
        val["target_rain"], proba
    )

    metadata = {
        "model": name,
        "threshold": float(best_threshold),
        "default_f1": float(default_metrics["f1"]),
        "optimized_f1": float(best_f1)
    }

    path = config.MODELS_DIR / "rain_threshold.json"

    with path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print(f"Default F1: {default_metrics['f1']:.4f}")
    print(f"Best threshold: {best_threshold:.2f}")
    print(f"Optimized F1: {best_f1:.4f}")
    print(f"Saved: {path.name}")

def main() -> None:
    """Select and save the best model for each prediction target."""
    for target, metric in METRICS.items():
        name, value = select_best(target)

        print(f"{target}: {name} ({metric}={value:.4f})")

        save_best_model(name, target)

        if target == "rain":
            save_rain_threshold(name)


if __name__ == "__main__":
    main()