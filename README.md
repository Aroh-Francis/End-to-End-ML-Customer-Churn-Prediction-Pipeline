# Telco Churn ML Project

This is a self-contained modular version of the training and serving workflow. It
uses the bundled Telco churn CSV, XGBoost, MLflow, FastAPI, and a Gradio UI.

## Layout

- `src/churn/data/`: CSV loading and data validation
- `src/churn/features/`: preprocessing and feature engineering
- `src/churn/serving/`: MLflow model loading and prediction
- `src/churn/api/`: FastAPI endpoints and Gradio UI
- `scripts/run_pipeline.py`: training, evaluation, and MLflow logging
- `data/raw/`: bundled input dataset
- `tests/`: focused data-validation tests
- `mlruns/`: MLflow run metadata and model artifacts required for predictions
- `artifacts/` and `data/processed/`: generated local outputs

## Setup

From this directory, create and activate a Python 3.11 virtual environment,
then install the project dependencies and package:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Train and evaluate

Run from this directory. The script resolves relative input paths against the
project root and stores MLflow tracking data under `./mlruns`.

```bash
python scripts/run_pipeline.py \
  --input "src/churn/data/process/WA_Fn-UseC_-Telco-Customer-Churn.csv" \
  --target Churn
```

Training writes the processed CSV to `data/processed/`, feature metadata to
`artifacts/`, and model, metrics, parameters, and run artifacts to `mlruns/`.

## Start the API and UI

Ensure `mlruns/` contains a finished model (train one if needed), then start
the combined FastAPI and Gradio application:

```bash
uvicorn churn.api.app:app --app-dir src --host 127.0.0.1 --port 8000
```

- API documentation: <http://127.0.0.1:8000/docs>
- Gradio interface: <http://127.0.0.1:8000/ui>

The API loads the newest finished MLflow model from `mlruns/` and uses its
matching `feature_columns.txt` artifact. Keep `mlruns/` in the repository so
the model is available when building or deploying from GitHub.

## Run with Docker

Build and run the image from the project root:

```bash
docker build -t telco-churn .
docker run --rm -p 8000:8000 telco-churn
```

The Docker build includes `mlruns/`, which must contain a finished model run.

## Tests

```bash
pytest
```
