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

Raw data (`data/raw/`) is committed, so the Open-Meteo API is not needed to
reproduce results. Run from the repo root:

    python -m src.features      # data/raw -> data/processed/daily.csv + features.csv

Optional: `python -m src.fetch` downloads raw data again. It skips cities whose
CSV already exists; delete a file in `data/raw/` to refresh that city.

Model evaluation tables are written to `results/` (one CSV per target:
temperature, wind, rain).

## Training and evaluation

    python -m src.baselines     # persistence baselines -> results/
    python -m src.train         # all models in MODELS (or: python -m src.train linear)

`src/train.py` holds the shared loop: tune on `train` (TimeSeriesSplit, scaler
inside a Pipeline), evaluate the best model on `val` (2026, train cities) and
`test` (unseen cities). To add a model, add an entry to `MODELS` in
`src/train.py` (estimator + parameter grid per target, grid keys prefixed with
`model__`). Results are merged into `results/{temp,wind,rain}_results.csv`.
Re-running `src.baselines` overwrites the result CSV files.
To reproduce the complete evaluation and regenerate all saved models,
run the following commands in order.

```bash
python -m src.features
python -m src.baselines
python -m src.train
python -m src.rain_balance
python -m src.select_models

## Machine learning models

Five machine learning approaches were implemented and compared against
a persistence baseline.

| Algorithm | Tuned hyperparameter | Tested values |
|---|---|---|
| Ridge Regression | alpha | 0.1, 1, 10, 100 |
| Logistic Regression | C | 0.01, 0.1, 1, 10 |
| k-Nearest Neighbors | n_neighbors | 5, 15, 30 |
| Random Forest | max_depth | 8, 16, None |
| Gradient Boosting | learning_rate | 0.05, 0.1, 0.2 |
| Multilayer Perceptron | hidden_layer_sizes | (32,), (64,), (64, 32) |

The linear approach uses Ridge Regression for temperature and wind,
and Logistic Regression for rain classification.

Hyperparameters are optimized using GridSearchCV with five-fold
TimeSeriesSplit on the training data. StandardScaler is included
inside each Pipeline and fitted separately on each training fold.

The training set contains ten cities with feature dates before 2026.
Validation uses the same cities in 2026. Zagreb and Lisbon are reserved
for testing generalization to unseen cities.

### Training individual models

Run the following commands from the repository root after generating
the features.

```bash
python -m src.train linear
python -m src.train knn
python -m src.train rf
python -m src.train gb
python -m src.train mlp
```

To train all five approaches in a single run, use:

```bash
python -m src.train
```

Each fitted Pipeline is saved in the models directory using the
filename pattern `{model}_{target}.joblib`.

### Class imbalance

The training dataset contains 72.89% dry days and 27.11% rainy days.
A rainy day is defined as a day with at least 1 mm of precipitation.

Two approaches were evaluated to improve rain classification.

- Class weighting using `class_weight="balanced"`.
- Decision threshold optimization to maximize validation F1.

Run the Random Forest imbalance experiments with:

```bash
python -m src.rain_balance
```

The following results were obtained on the validation set.

| Model | Threshold | ROC-AUC | F1 | Brier |
|---|---:|---:|---:|---:|
| Persistence | 0.50 | 0.6560 | 0.4889 | 0.2631 |
| Random Forest | 0.50 | 0.7850 | 0.4404 | 0.1531 |
| Balanced RF | 0.50 | 0.7850 | 0.5533 | 0.1795 |
| RF with optimized threshold | 0.30 | 0.7850 | 0.5576 | 0.1531 |
| Balanced RF with optimized threshold | 0.45 | 0.7850 | 0.5580 | 0.1795 |

Threshold optimization improved F1 while preserving the original
predicted probabilities and their Brier score.

### Model selection and persistence

The best models are selected using validation scores.

- Temperature and wind use the lowest MAE.
- Rain uses the highest ROC-AUC.

Run the selection script after training all models.

```bash
python -m src.select_models
```

The selected Pipelines are copied to the filenames expected by
the prediction services.

| Target | Selected model | File |
|---|---|---|
| Temperature | MLP | models/temp.joblib |
| Wind | Random Forest | models/wind.joblib |
| Rain | Gradient Boosting | models/rain.joblib |

Each Pipeline contains the fitted StandardScaler and estimator.

The decision threshold for the selected rain model is optimized
on the validation set and saved in `models/rain_threshold.json`.
The current threshold is 0.21.

The rain service should obtain the probability using `predict_proba`
and classify a day as rainy when the probability is greater than
or equal to the saved threshold.

### Final model results

| Target | Metric | Validation | Test |
|---|---|---:|---:|
| Temperature | MAE (°C) | 1.7934 | 1.8272 |
| Temperature | RMSE (°C) | 2.3173 | 2.3895 |
| Wind | MAE (km/h) | 4.8040 | 3.9812 |
| Wind | RMSE (km/h) | 7.0343 | 5.1403 |
| Rain | ROC-AUC | 0.7858 | 0.8359 |
| Rain | F1 (threshold 0.21) | 0.5547 | 0.5864 |
| Rain | Brier score | 0.1535 | 0.1319 |

The test set was excluded from hyperparameter tuning, model
selection and decision threshold optimization.

Some MLP cross-validation fits reached their iteration limit.
The selected MLP configurations converged when fitted on the
full training set.

## Project structure

- `data/raw/`: data as downloaded from the API (committed)
- `data/processed/`: generated by `src.features`, not in git
- `results/`: evaluation tables (CSV)
- `src/`: data fetching, feature engineering, training, evaluation and model selection
- `models/`: fitted machine learning Pipelines and rain decision threshold
- `notebooks/`: analysis and model comparison
- `services/`: the three model APIs
- `client/`: web client

## Data

Weather data by [Open-Meteo.com](https://open-meteo.com/), licensed under
CC BY 4.0. Hourly data comes from the Historical Forecast API, i.e. the output
of weather models and not station measurements.