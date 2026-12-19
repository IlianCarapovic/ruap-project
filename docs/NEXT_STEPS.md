# Next steps

Status: data pipeline, split, metrics, baselines and the shared training loop
(`src/train.py`) are done. One model (`linear`: Ridge / LogisticRegression) is
already tuned and evaluated, so the whole flow is verified.

## Git workflow (important)

Work ONLY on the branch `models-knn-rf-mlp`, never directly on `main`.

    git pull
    git checkout models-knn-rf-mlp
    # ... edit, run, then:
    git add src/train.py results
    git commit -m "Add kNN model"        # commit after each model
    git push                              # pushes to the branch, not main

When all three models are done, open a Pull Request on GitHub:
`models-knn-rf-mlp` -> `main`. Do NOT merge it yourself: wait for review
(leakage check, rules below). After the merge, `git checkout main && git pull`.

If `git pull` reports a conflict in `src/train.py`, stop and ask; do not
resolve it blindly.

## Setup (once)

    git pull
    python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python -m src.features        # builds data/processed/features.csv
    python -m src.train linear    # sanity check, takes about a minute

## Task 1: add models (main task)

Add entries to `MODELS` in `src/train.py`: **kNN, RandomForest, GradientBoosting,
MLP** (use scikit-learn's `GradientBoostingRegressor/Classifier` or
`HistGradientBoosting*`; XGBoost only if you add it to `requirements.txt`).

Each entry has the same shape: one `(estimator, param_grid)` per target.

    "knn": {
        "temp": (KNeighborsRegressor(), {"model__n_neighbors": [5, 15, 30]}),
        "wind": (KNeighborsRegressor(), {"model__n_neighbors": [5, 15, 30]}),
        "rain": (KNeighborsClassifier(), {"model__n_neighbors": [5, 15, 30]}),
    },

Rules:
- Grid keys start with `model__` (the estimator is a step in a Pipeline).
- For `rain` use a classifier with `predict_proba` (Ridge has none).
- Set `random_state=SEED` where the estimator supports it.
- Keep grids small (3-4 values per parameter); RandomForest and MLP are slow.
- Run one model at a time: `python -m src.train knn`.
- Do NOT change `split.py`, `evaluate.py` or the loop in `run_model`.
  If something needs changing, ask first.
- Do NOT tune on the test cities (zagreb, lisabon). Tuning happens on train only.
- `city` is never a feature.

Done when: `results/{temp,wind,rain}_results.csv` contain rows for the model on
`val` and `test`, with `best_params`. Commit `src/train.py` and `results/`.

## Task 1b: class imbalance for rain

Rain F1 at threshold 0.5 is below the baseline. Compare (a) `class_weight="balanced"`
(b) tuning the decision threshold on `val` (c) optionally over/undersampling.
Report the comparison as extra rows in `results/rain_results.csv` (e.g. model name
`rf_balanced`). Never tune the threshold on the test cities.

## Task 1c: save the best models (needed for the services)

After the comparison, save the best fitted `Pipeline` (scaler + model) per target:

    joblib.dump(search.best_estimator_, config.ROOT / "models" / f"{name}_{target}.joblib")

Add this to `run_model` (create `models/` if missing). Then pick the best model per
target by validation score and save it as `models/temp.joblib`, `models/wind.joblib`,
`models/rain.joblib`: these exact names are what the FastAPI services will load.
If a file is larger than ~50 MB, add it to `.gitignore` and document in the README
how to regenerate it. Add `joblib` to `requirements.txt`.

## Task 2 (can run in parallel): extras without model dependencies

- `docs/literature.md`: 5-8 sources on weather prediction with ML, 3-4 lines each
  (what they did, what we can reuse).
- Inferential statistics notebook in `notebooks/`: Kruskal-Wallis / ANOVA between
  cities, chi-square for rain today -> tomorrow, Mann-Whitney winter vs summer,
  confidence intervals.

## Known limitations / ideas

- Rain F1 at threshold 0.5 is below the baseline (class imbalance). Fix with
  `class_weight` or threshold tuning; this is a graded extra.
- `TimeSeriesSplit` cuts by row order sorted by date, so one date can straddle a
  fold boundary across cities (negligible leakage). Mention it in the report.
- Re-running `python -m src.baselines` overwrites the results CSVs; run
  `python -m src.train` afterwards.

## Later (not yet)

After the models are saved: the 3 FastAPI services (built together by the two
ML teammates), the web client (Kreso), SQLite database, pytest. Add `fastapi`
and `uvicorn` to `requirements.txt` when the services start.

Ask the repo owner before starting the services: the API contract (request and
response JSON) is agreed first so the client can be built against mocks.
