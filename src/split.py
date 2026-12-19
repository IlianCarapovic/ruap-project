import pandas as pd
from src import config

TARGETS = ["target_temp_max", "target_wind_max", "target_rain"]
NON_FEATURES = ["city", "date", "latitude", "longitude", "elevation"] + TARGETS

def load_features() -> pd.DataFrame:
    return pd.read_csv(config.PROCESSED_DIR / "features.csv", parse_dates=["date"])

def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in NON_FEATURES]

def time_city_split(df: pd.DataFrame, val_start: str = "2026-01-01"):
    is_train_city = df["city"].isin(list(config.TRAIN_CITIES))
    train = df[is_train_city & (df["date"] < val_start)]
    val = df[is_train_city & (df["date"] >= val_start)]
    test = df[~is_train_city]

    return train, val, test