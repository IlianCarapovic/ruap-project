import pandas as pd
import requests
from src import config
import time


def fetch_city(name: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Vrati satne podatke za jedan grad."""
    city = config.ALL_CITIES[name]
    params = {
        "latitude": city["latitude"],
        "longitude": city["longitude"],
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(config.HOURLY_VARS),
        "timezone": "auto"
    }
    response = requests.get(config.API_URL, params=params, timeout=30)
    response.raise_for_status()
    data = response.json()
    df = pd.DataFrame(data["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    df["city"] = name
    df["elevation"] = data["elevation"]
    df["latitude"] = data["latitude"]
    df["longitude"] = data["longitude"]

    return df

def save_raw(df: pd.DataFrame, name: str) -> None:
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = config.RAW_DIR/f"{name}.csv"
    df.to_csv(path, index=False)


def main() -> None:
    for name in config.ALL_CITIES.keys():
        path = config.RAW_DIR/f"{name}.csv"
        if  path.exists():
            print(f"City:{name} is already downloaded")
        else:
            df = fetch_city(name, config.START_DATE, config.END_DATE)
            save_raw(df, name)
            time.sleep(1)


if __name__ == "__main__":
    main()

