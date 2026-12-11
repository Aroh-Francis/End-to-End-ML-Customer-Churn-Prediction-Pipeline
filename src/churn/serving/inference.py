"""Retrieve the most recent local model and generate churn predictions."""

import os
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MLRUNS_DIR = PROJECT_ROOT / "mlruns"
MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
mlflow.set_tracking_uri(MLRUNS_DIR.as_uri())

BINARY_MAP = {
    "gender": {"Female": 0, "Male": 1},
    "Partner": {"No": 0, "Yes": 1},
    "Dependents": {"No": 0, "Yes": 1},
    "PhoneService": {"No": 0, "Yes": 1},
    "PaperlessBilling": {"No": 0, "Yes": 1},
}

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]


@lru_cache(maxsize=1)
def _load_model_and_features() -> tuple[object, list[str]]:
    client = MlflowClient(tracking_uri=MLRUNS_DIR.as_uri())
    experiments = client.search_experiments()
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id for experiment in experiments],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
        max_results=500,
    )

    for run in runs:
        logged_models = client.search_logged_models(
            experiment_ids=[run.info.experiment_id],
            filter_string=(
                f"source_run_id = '{run.info.run_id}' "
                "AND name = 'model' AND status = 'READY'"
            ),
            max_results=1,
        )
        if not logged_models:
            continue

        logged_model = logged_models[0]
        model_path = (
            MLRUNS_DIR
            / run.info.experiment_id
            / "models"
            / logged_model.model_id
            / "artifacts"
        )
        if not (model_path / "MLmodel").is_file():
            raise FileNotFoundError(f"MLflow model files not found: {model_path}")

        feature_path = (
            MLRUNS_DIR
            / run.info.experiment_id
            / run.info.run_id
            / "artifacts"
            / "feature_columns.txt"
        )
        if not feature_path.is_file():
            raise FileNotFoundError(f"Model feature list not found: {feature_path}")

        model = mlflow.pyfunc.load_model(str(model_path))
        with open(feature_path, encoding="utf-8") as feature_file:
            feature_columns = [
                line.strip() for line in feature_file if line.strip()
            ]
        return model, feature_columns

    raise FileNotFoundError(
        f"No finished MLflow run with a ready model found in {MLRUNS_DIR}. "
        "Run the training pipeline before starting predictions."
    )


def _serve_transform(
    df: pd.DataFrame, feature_columns: list[str]
) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip()

    for column in NUMERIC_COLS:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0)

    for column, mapping in BINARY_MAP.items():
        if column in df.columns:
            df[column] = (
                df[column]
                .astype(str)
                .str.strip()
                .map(mapping)
                .astype("Int64")
                .fillna(0)
                .astype(int)
            )

    object_columns = df.select_dtypes(include=["object"]).columns
    if len(object_columns):
        df = pd.get_dummies(df, columns=object_columns, drop_first=True)

    boolean_columns = df.select_dtypes(include=["bool"]).columns
    if len(boolean_columns):
        df[boolean_columns] = df[boolean_columns].astype(int)

    return df.reindex(columns=feature_columns, fill_value=0)


def predict(input_dict: dict) -> str:
    model, feature_columns = _load_model_and_features()
    features = _serve_transform(pd.DataFrame([input_dict]), feature_columns)
    predictions = model.predict(features)

    if hasattr(predictions, "tolist"):
        predictions = predictions.tolist()
    result = predictions[0] if isinstance(predictions, (list, tuple)) else predictions

    if result == 1:
        return "Likely to churn"
    return "Not likely to churn"
