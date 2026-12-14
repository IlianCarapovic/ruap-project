# Tomorrow's Weather: ML Services in the Cloud

A web application where the user enters a city and gets three predictions for
tomorrow: temperature (regression), probability of rain (classification) and
maximum wind speed (regression). Each model is exposed as its own web service
with its own API, and the client application consumes those APIs. The client
also shows a 7-day forecast and compares our predictions with the Open-Meteo
forecast.

University project for Service Computing and Data Analysis (RUAP),
FERIT Osijek.

Authors: Ilian Čarapović, Marko Bosanac, Marin Krešo

## Models

- Temperature (regression)
- Rain, yes/no with probability (classification)
- Maximum wind speed (regression)

## Setup

    python -m venv .venv
    # Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
    pip install -r requirements.txt
    python -m src.fetch

## Project structure

- `data/raw/`: data as downloaded from the API
- `data/processed/`: cleaned data with features
- `src/`: data fetching and feature engineering
- `notebooks/`: analysis and model comparison
- `services/`: the three model APIs
- `client/`: web client

## Data

Weather data by [Open-Meteo.com](https://open-meteo.com/), licensed under
CC BY 4.0. Hourly data comes from the Historical Forecast API, i.e. the output
of weather models and not station measurements.