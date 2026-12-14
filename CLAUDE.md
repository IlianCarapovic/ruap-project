# RUAP project: Tomorrow's Weather

Student project (FERIT Osijek, RUAP). I write the code myself; you help, explain and review.
Answer in Croatian. Code, comments, names and commit messages in English. Be brief.

## Goal
City → predictions for TOMORROW: max temperature (regression), rain yes/no + probability
(classification), max wind (regression). Each model is its own web service with its own API;
`client/` consumes the 3 APIs, shows a 7-day forecast and compares with Open-Meteo's forecast.

## Layout
- `src/config.py` paths, cities, dates · `src/fetch.py` download · `src/features.py` hourly→daily (+ future features; same code used by training AND services)
- Run from repo root: `python -m src.fetch`, `python -m src.features`
- `notebooks/` analysis · `services/` model APIs · `client/` web client · `models/` saved models (joblib)

## Data
- Open-Meteo Historical Forecast API, hourly, 2022-01-01..2026-11-30, no gaps/NaN
- Train cities: osijek, split, senj, gospic, innsbruck, hamburg, varsava, helsinki, madrid, atena
- Test cities (unseen): zagreb, lisabon
- `data/processed/daily.csv`: one row per city+day. Targets = groupby(city).shift(-1)

## Rules
- NEVER read whole files in `data/`, they are huge. Use `head`, `wc -l` or a short pandas snippet.
- Don't read `.ipynb` whole (outputs). Read only the cells needed.
- Split by TIME (e.g. train ≤2025, validate 2026) and by CITY. Never a random split.
- Lag/rolling features per city, only from past data (no leakage).
- Always compare to baselines: persistence; "rain tomorrow if rain today".
- Metrics: MAE/RMSE (temp, wind); ROC-AUC, F1, Brier (rain).
- Match the existing style: small functions, pandas, `from src import config`.
- Don't commit or push unless I ask.

## Status (update after each step)
- [x] fetch, hourly→daily
- [ ] EDA · features · baselines · models · 3 services · client · README results

## Open questions
Rain threshold 0.1 vs 1 mm? Local FastAPI vs Azure ML? temp_max vs temp_mean?
