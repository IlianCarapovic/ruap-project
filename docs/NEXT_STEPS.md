# Next steps

Status: data pipeline, split, metrics, baselines and the shared training loop
(`src/train.py`) are done. One model (`linear`: Ridge / LogisticRegression) is
already tuned and evaluated, so the whole flow is verified.

## Setup (once)

    git pull
    python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python -m src.features        # builds data/processed/features.csv
    python -m src.train linear    # sanity check, takes about a minute

## Task 1: add models (main task)

Add entries to `MODELS` in `src/train.py`: **kNN, RandomForest, MLP**
(GradientBoosting/XGBoost is taken by the other teammate).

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

Feature selection, repeated splits, pytest (leakage test), the 3 FastAPI
services, the client and the SQLite database. Add `joblib`, `fastapi` and
`uvicorn` to `requirements.txt` when those start.
