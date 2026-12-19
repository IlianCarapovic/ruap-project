"""Značajke i ciljevi. Isti kod koriste treniranje i servisi."""
import numpy as np
import pandas as pd

from src import config


def load_raw() -> pd.DataFrame:
    parts = []
    for city in config.ALL_CITIES:
        df = pd.read_csv(config.RAW_DIR / f"{city}.csv", parse_dates=["time"])
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def save_processed(df: pd.DataFrame, name: str) -> None:
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = config.PROCESSED_DIR / f"{name}.csv"
    df.to_csv(path, index=False)


def check_hourly(df: pd.DataFrame) -> None:
    dup = df.duplicated(["time", "city"]).sum()
    if dup > 0:
        raise ValueError(f"Duplicate rows: {dup}")
    if (df["precipitation"] < 0).any():
        raise ValueError("Precipitation can not be less than 0")
    if (df["wind_speed_10m"] < 0).any():
        raise ValueError("Wind speed can not be less than 0")
    if not df["relative_humidity_2m"].between(0, 100).all():
        raise ValueError("Relative humidity needs to be between 0 and 100")
    if not df["cloud_cover"].between(0, 100).all():
        raise ValueError("Cloud cover needs to be between 0 and 100")
    if not df["pressure_msl"].between(900, 1100).all():
        raise ValueError("Pressure needs to be between 900 and 1100")
    print(df.groupby("city").size())
    print(df.isna().sum())


def hourly_to_daily(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = df["time"].dt.normalize()
    rad = np.deg2rad(df["wind_direction_10m"])
    df["wind_dir_sin"] = np.sin(rad)
    df["wind_dir_cos"] = np.cos(rad)

    daily = df.groupby(["city", "date"]).agg(
        temp_mean=("temperature_2m", "mean"),
        temp_max=("temperature_2m", "max"),
        temp_min=("temperature_2m", "min"),
        wind_max=("wind_speed_10m", "max"),
        wind_mean=("wind_speed_10m", "mean"),
        pressure_mean=("pressure_msl", "mean"),
        pressure_min=("pressure_msl", "min"),
        humidity_mean=("relative_humidity_2m", "mean"),
        cloud_mean=("cloud_cover", "mean"),
        wind_dir_sin=("wind_dir_sin", "mean"),
        wind_dir_cos=("wind_dir_cos", "mean"),
        precip_sum=("precipitation", "sum"),
        hours=("time", "count"),
        elevation=("elevation", "first"),
        latitude=("latitude", "first"),
        longitude=("longitude", "first"),
    ).reset_index()

    daily = daily[daily["hours"] == 24].drop(columns="hours")
    return daily.sort_values(["city", "date"]).reset_index(drop=True)


def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["city", "date"]).copy()
    g = df.groupby("city")
    df["target_temp_max"] = g["temp_max"].shift(-1)
    df["target_wind_max"] = g["wind_max"].shift(-1)
    df["target_rain"] = (g["precip_sum"].shift(-1) >= 1).astype(float)
    df.loc[df["target_temp_max"].isna(), "target_rain"] = np.nan
    return df


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    g = df.groupby("city")
    for col in ["temp_max", "wind_max", "precip_sum", "pressure_mean"]:
        for k in (1, 2, 3):
            df[f"{col}_lag{k}"] = g[col].shift(k)
    df["pressure_change_1d"] = df["pressure_mean"] - df["pressure_mean_lag1"]
    return df


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    g = df.groupby("city")
    for col, name in [("temp_max", "temp_max"), ("wind_max", "wind_max"), ("precip_sum", "precip")]:
        df[f"{name}_roll7_mean"] = g[col].transform(lambda s: s.rolling(7, min_periods=7).mean())
    df["precip_roll7_sum"] = g["precip_sum"].transform(lambda s: s.rolling(7, min_periods=7).sum())
    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    doy = pd.to_datetime(df["date"]).dt.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return df


def build_features(daily: pd.DataFrame) -> pd.DataFrame:
    daily = daily.sort_values(["city", "date"])
    return add_calendar_features(add_rolling_features(add_lag_features(daily)))


def main() -> None:
    raw = load_raw()
    check_hourly(raw)
    daily = hourly_to_daily(raw)
    save_processed(daily, "daily")
    print(daily.shape)
    print(daily.isna().sum())

    feats = add_targets(build_features(daily)).dropna().reset_index(drop=True)
    save_processed(feats, "features")
    print(feats.shape)


if __name__ == "__main__":
    main()