from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
API_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
HOURLY_VARS = ["temperature_2m", "precipitation", "wind_speed_10m", "pressure_msl", "relative_humidity_2m", "cloud_cover", "wind_direction_10m"]

TRAIN_CITIES = {
    "osijek": {"latitude": 45.55066, "longitude": 18.6942},
    "split": {"latitude": 43.50891, "longitude": 16.43915},
    "senj": {"latitude": 44.98944, "longitude": 14.90583},
    "gospic": {"latitude": 44.54611, "longitude": 15.37472},
    "innsbruck": {"latitude": 47.26266, "longitude": 11.39454},
    "hamburg": {"latitude": 53.55073, "longitude": 9.99302},
    "varsava": {"latitude": 52.23, "longitude": 21.01},
    "helsinki": {"latitude": 60.16952, "longitude": 24.93545},
    "madrid": {"latitude": 40.4165,"longitude": -3.70256},
    "atena": {"latitude": 37.98376,"longitude": 23.72784}
}

TEST_CITIES = {
    "zagreb": {"latitude": 45.81444,"longitude": 15.97798},
    "lisabon": {"latitude": 38.72509,"longitude": -9.1498},
}

ALL_CITIES = {**TRAIN_CITIES, **TEST_CITIES}

START_DATE = "2022-01-01"
END_DATE = "2026-11-30"
