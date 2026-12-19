# Rental Price Estimator (Santo Domingo)

## What it is

A compact Streamlit demo that estimates monthly rental prices from property features using a scikit-learn linear regression pipeline. The interface is in Spanish for local real estate users.

This original demo has been superseded by [Tasador SD](https://github.com/Criscarr26/tasador-sd), which is the active platform. This repository stays intentionally small as the original model and training example.

## Problem

Rental prices vary by sector and property features. The demo shows an end-to-end example of generating a dataset, training a model, and estimating a rent from a consistent feature schema.

## Features

- Reproducible generator for 500 synthetic rows across 10 sectors.
- Training pipeline with sector one-hot encoding and scaled numeric features.
- Hold-out evaluation, metrics JSON, and diagnostic plots.
- Streamlit form with an estimate, error range, and sector comparison chart.
- Training input validation for required columns, missing values, numeric values, and positive rents.

## How it works

`generate_data.py` writes `data/rentals_sd.csv`. `train.py` validates the CSV, uses a seeded 80/20 split, fits preprocessing and linear regression on the training split, then saves the model and metrics. `app.py` loads those artifacts and predicts from the form inputs; it does not train at runtime.

Example workflow:

```powershell
python generate_data.py
python train.py
streamlit run app.py
```

## Stack

Python 3.10+, pandas, NumPy, scikit-learn, joblib, matplotlib, Streamlit, and Plotly.

## Structure

- `generate_data.py`: seeded synthetic data generator.
- `train.py`: dataset validation, model training, evaluation, and artifact generation.
- `app.py`: Spanish Streamlit demo.
- `data/rentals_sd.csv`: committed synthetic 500-row dataset.
- `models/`: committed model and metrics used by the app.
- `reports/`: committed diagnostic plots from training.
- `tests/`: tests for the data contract and recorded model metrics.

## Setup

Requires Python 3.10 or later.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Usage

Launch the existing trained demo:

```powershell
streamlit run app.py
```

Regenerate and retrain the demonstration artifacts:

```powershell
python generate_data.py
python train.py
```

Example feature record: `{"sector":"Bella Vista","area_m2":100,"bedrooms":2,"bathrooms":2,"parking_spots":1,"furnished":0,"age_years":5}`. The app returns an indicative monthly DOP estimate.

## Tests

```powershell
python -m unittest discover -s tests -v
```

The tests check the 500-row dataset, required and valid training inputs, and the committed hold-out metrics: MAE RD$3,983.23, RMSE RD$6,749.33, and R² 0.9283.

## Synthetic data

All 500 training rows are synthetic and generated from configured sector base rents, feature contributions, random noise, and simulated outliers. The generator is seeded for reproducibility. The dataset and metrics are demonstration artifacts, not current observed rents, a real-world benchmark, or an official appraisal.

## Limitations

The model's reported metrics measure a hold-out split from the synthetic generator, so they do not establish accuracy on actual listings or a changing market. The estimator omits important property and location details, and predictions outside its training distribution may be unreliable.

## Next steps

Use the active Tasador SD platform for ongoing product work. Any future use of real listings in this demo should preserve its CSV feature contract, document provenance, and re-evaluate on representative, permitted data.
