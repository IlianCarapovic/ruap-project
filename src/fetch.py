import pandas as pd
import requests
from src import config
import time

def year_ranges(start_date: str, end_date: str) -> list[tuple[str, str]]:
    ranges = []
    for year in range(int(start_date[:4]), int(end_date[:4]) + 1):
        start = max(start_date, f"{year}-01-01")
        end = min(end_date, f"{year}-12-31")
        ranges.append((start, end))
    return ranges

def fetch_chunk(name: str, start_date: str, end_date: str) -> pd.DataFrame:
    city = config.ALL_CITIES[name]
    params = {
        "latitude": city["latitude"],
        "longitude": city["longitude"],
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(config.HOURLY_VARS),
        "timezone": "auto"
    }
    for attempt in range(5):
        try:
            response = requests.get(config.API_URL, params=params, timeout=120)
            break
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
            print(f"Timeout, try: {attempt + 1}/5")
            time.sleep(5 * (attempt+1))
    else:
        raise RuntimeError(f"Fetch not completed {name} ({start_date})")
    response.raise_for_status()
    data = response.json()
    df = pd.DataFrame(data["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    df["city"] = name
    df["elevation"] = data["elevation"]
    df["latitude"] = data["latitude"]
    df["longitude"] = data["longitude"]

    return df

def fetch_city(name: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Vrati satne podatke za jedan grad, godinu po godinu."""
    parts = []
    for start, end in year_ranges(start_date, end_date):
        print(f"  {name}: {start} -> {end}")
        parts.append(fetch_chunk(name, start, end))
        time.sleep(2)
    return pd.concat(parts, ignore_index=True)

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
            print(f"City:{name} is downloaded")
            time.sleep(1)


if __name__ == "__main__":
    main()

