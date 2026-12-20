"""Class imbalance experiments for rain prediction."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config, evaluate
from src.split import feature_columns, load_features, time_city_split
from src.train import SEED


def build_rf(class_weight=None):
    """Build a Random Forest pipeline for rain prediction."""
    return Pipeline([
        ("scale", StandardScaler()),
        ("model", RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            random_state=SEED,
            class_weight=class_weight
        ))
    ])

def find_best_threshold(y_true, proba):
    """Find the decision threshold that maximizes validation F1."""
    best_threshold = 0.5
    best_f1 = -1.0

    for i in range(1, 100):
        threshold = i / 100

        metrics = evaluate.classification_metrics(
            y_true, proba, threshold=threshold
        )

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_threshold = threshold

    return best_threshold, best_f1

def save_rain_results(rows: list) -> None:
    """Merge rain experiments with existing evaluation results."""
    filename = "rain_results.csv"
    path = config.RESULTS_DIR / filename

    new = pd.DataFrame(rows)

    if path.exists():
        old = pd.read_csv(path, dtype=str, keep_default_na=False)
        old = old[~old["model"].isin(new["model"].unique())]
        new = pd.concat([old, new], ignore_index=True)

    evaluate.save_results(new.to_dict("records"), filename)

def main() -> None:
    """Evaluate class balancing and threshold tuning for rain."""
    train, val, test = time_city_split(load_features())
    train = train.sort_values("date")
    cols = feature_columns(train)

    models = {
        "rf": build_rf(),
        "rf_balanced": build_rf(class_weight="balanced"),
    }

    rows = []

    for name, model in models.items():
        model.fit(train[cols], train["target_rain"])

        val_proba = model.predict_proba(val[cols])[:, 1]

        best_threshold, best_f1 = find_best_threshold(
            val["target_rain"], val_proba
        )

        print(f"\nModel: {name}")
        print(f"Best threshold: {best_threshold:.2f}")
        print(f"Validation F1: {best_f1:.4f}")

        variants = {
            f"{name}_threshold": best_threshold,
        }

        if name == "rf_balanced":
            variants["rf_balanced"] = 0.5

        for split_name, df in (("val", val), ("test", test)):
            proba = model.predict_proba(df[cols])[:, 1]

            for variant, threshold in variants.items():
                metrics = evaluate.classification_metrics(
                    df["target_rain"], proba, threshold=threshold
                )

                metrics["best_params"] = str({
                    "model__max_depth": 8,
                    "model__class_weight": model.named_steps["model"].class_weight,
                    "threshold": threshold
                })

                evaluate.add_result(
                    rows, variant, "rain", split_name, metrics
                )

    save_rain_results(rows)
    print("\nRain experiment results saved successfully.")


if __name__ == "__main__":
    main()