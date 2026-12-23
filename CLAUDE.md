# RUAP project: Tomorrow's Weather
 
Student project (FERIT Osijek, RUAP). I write the code myself; you are my mentor.
Answer in Croatian. Code, comments, names and commit messages in English. Be brief.
 
## How to help
- I write all project code myself (src/, notebooks/, services/, client/). NEVER edit those files.
- When I don't know how to do something: show the code in the chat (complete function, ready to copy),
  say exactly where it goes (file + after which function), and explain each non-obvious line in 1 sentence.
- Keep snippets as small as possible: only the new/changed function, not the whole file.
- When I ask for a review: read my code, list bugs and leakage risks, show the corrected lines.
- When I'm stuck on an error: explain the cause first, then show the fix.
- You may run read-only commands (head, python -c, running my scripts) to check my code.
 
## Chores you DO yourself (no need to ask me first)
- Update the Status / Open questions in CLAUDE.md after each finished step.
- Keep requirements.txt and .gitignore up to date.
- Update README.md (setup, how to run, results) when something changes.
- git add + commit with a clear English message when I say "commit" or a step is done.
  Never push unless I say "push".
 
## Token economy
- Don't explore the repo: the layout is below. Read only the files I name or that the task needs.
- Don't re-read a file you already read in this session unless it changed.
- No recaps or summaries after a task; one line "done + what changed" is enough.
- When running scripts, trim output (`| tail -20`) and print shapes/summaries, never whole DataFrames.
- To look into a notebook, print only cell sources with a short python snippet, not outputs.
- Don't spawn subagents unless I ask.
- If a task would need many files or a long run, say so in one line and ask first.
 
## Models
- Default model is `opusplan` (set in .claude/settings.json): Opus in plan mode, Sonnet otherwise.
- If I ask something hard (feature design, data split, why a model performs badly) and we're NOT in plan mode,
  tell me in one line: "Ovo je teže, prebaci na plan mode (Shift+Tab)."
- If I'm on `opus` for simple stuff (explanations, small errors, commits, README), remind me in one line
  that `/model` → `sonnet` or `haiku` is enough, and to switch back to `opusplan` afterwards.
 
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
 
## Status (update after each step)
- [x] fetch, hourly→daily
- [x] EDA (distributions, persistence, rain persistence, seasonality, Spearman correlation; rain = precip_sum >= 1 mm)
- [x] split.py, evaluate.py (metrics + results CSV in results/)
- [x] baselines (persistence; results/*.csv)
- [x] features (daily -> features.csv, lag/rolling/calendar)
- [x] train.py (shared loop, Pipeline + TimeSeriesSplit tuning, merged results CSVs) + linear model (Ridge/LogReg)
- [x] models kNN, RandomForest, GradientBoosting, MLP + class imbalance (class_weight + threshold) + models/*.joblib saved + select_models.py (best by val)
- [x] literature review (docs/literature.md), inferential statistics notebook
- [ ] merge models-knn-rf-mlp -> main · 3 services (owner + colleague) · client (Kreso) · README results · pytest · SQLite

## Grading criteria (criteria/criteria.pdf; * = mandatory)
Mandatory:
- [~] Problem + dataset description* (EDA exists, text goes to README)
- [~] Cleaning/formatting* (done in daily.csv; document scaling/encoding when used; `city` is NOT a feature)
- [~] Tune hyperparameters of >= 5 algorithms* (5/5 done) (Ridge/LogReg, kNN, RandomForest, GradientBoosting/XGBoost, MLP)
- [ ] Thorough comparison of algorithms* (baselines + 5 models, all metrics, multiple splits; results table in CSV)
- [ ] Deploy as REST API* (3 FastAPI services)
- [ ] Client input UI* + [ ] communication with deployed models*

Extras we WILL do:
- [x] Descriptive statistics (EDA)
- [x] Literature review (5-8 sources, notes in `docs/literature.md`)
- [x] Inferential statistics (Kruskal-Wallis/ANOVA between cities, chi-square rain today->tomorrow, Mann-Whitney winter vs summer, CIs)
- [x] Class imbalance for rain (class_weight vs over/undersampling vs threshold tuning)
- [ ] Feature selection (filter: mutual information; wrapper: RFE/permutation importance)
- [ ] Repeated experiments with different splits (TimeSeriesSplit + leave-city-out, fixed seeds)
- [ ] Comparison with literature/external: Open-Meteo forecast as benchmark
- [ ] Database (SQLite) for user records (query history, saved cities)
- [ ] Own API with GET endpoints from the DB (history, accuracy stats)
- [ ] App testing (pytest: leakage test for features, API tests)
- [ ] UX: accuracy chart of our models vs Open-Meteo, stats per city

Optional (only if time): auth (JWT), own algorithm variant (stacking/ensemble), gamification/wiki.

## Open questions
Rain threshold final (1 mm)? Local FastAPI vs Azure ML? temp_max vs temp_mean?
 