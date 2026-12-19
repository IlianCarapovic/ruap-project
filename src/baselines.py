import pandas as pd
from src import config, evaluate
from src.split import load_features, time_city_split

# baseline name -> (target column, column used as prediction)
REGRESSION = {"temp": ("target_temp_max", "temp_max"),
              "wind": ("target_wind_max", "wind_max")}


def persistence_pred(df: pd.DataFrame, source_col: str) -> pd.Series:
    """Tomorrow = today: just return today's value."""
    return df[source_col]


def rain_today_proba(df: pd.DataFrame) -> pd.Series:
    """P(rain tomorrow) = 1.0 if it rained today (precip_sum >= 1), else 0.0."""
    return (df["precip_sum"] >= 1).astype(float)


def run_baselines(splits: dict, rows: list) -> None:
    for split_name, df in splits.items():
        for target, (y_col, x_col) in REGRESSION.items():
            metrics = evaluate.regression_metrics(df[y_col], persistence_pred(df, x_col))
            evaluate.add_result(rows, "persistence", target, split_name, metrics)
        metrics = evaluate.classification_metrics(df["target_rain"], rain_today_proba(df))
        evaluate.add_result(rows, "persistence", "rain", split_name, metrics)


def main() -> None:
    train, val, test = time_city_split(load_features())
    rows = []
    run_baselines({"val": val, "test": test}, rows)
    # one CSV per target
    for target in ["temp", "wind", "rain"]:
        evaluate.save_results([r for r in rows if r["target"] == target], f"{target}_results.csv")


if __name__ == "__main__":
    main()
