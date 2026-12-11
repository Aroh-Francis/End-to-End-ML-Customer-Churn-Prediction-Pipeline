"""Train, evaluate, and log the Telco churn model."""

import json
import joblib
import os
import time
from pathlib import Path

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

PROJECT_ROOT = Path(__file__).resolve().parents[3]

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from churn.data.load import load_data
from churn.data.validation import validate_telco_data
from churn.features.engineering import build_features
from churn.features.preprocessing import preprocess_data


def main(args):
    """Run the complete model training workflow."""
    mlruns_dir = PROJECT_ROOT / "mlruns"
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    tracking_uri = mlruns_dir.as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    print(f" MLflow tracking store: {tracking_uri}")
    mlflow.set_experiment(args.experiment)

    with mlflow.start_run():
        mlflow.log_param("model", "xgboost")
        mlflow.log_param("threshold", args.threshold)
        mlflow.log_param("test_size", args.test_size)

        print("Loading data...")
        input_path = Path(args.input)
        if not input_path.is_absolute():
            input_path = PROJECT_ROOT / input_path
        df = load_data(str(input_path))
        print(f"Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")

        print("Validating data quality with Great Expectations...")
        is_valid, failed = validate_telco_data(df)
        mlflow.log_metric("data_quality_pass", int(is_valid))

        if not is_valid:
            mlflow.log_text(json.dumps(failed, indent=2),
                            artifact_file="failed_expectations.json")
            raise ValueError(f"Data quality check failed. Issues: {failed}")
        else:
            print("Data validation passed. Logged to MLflow.")

        print("Preprocessing data...")
        df = preprocess_data(df)

        processed_path = (
            PROJECT_ROOT / "data" / "processed" / "telco_churn_processed.csv"
        )
        processed_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(processed_path, index=False)
        print(
            f"Processed dataset saved to {processed_path} | Shape: {df.shape}")

        print(" Building features...")
        target = args.target
        if target not in df.columns:
            raise ValueError(f"Target column '{target}' not found in data")

        df_enc = build_features(df, target_col=target)

        for c in df_enc.select_dtypes(include=["bool"]).columns:
            df_enc[c] = df_enc[c].astype(int)
        print(f"Feature engineering completed: {df_enc.shape[1]} features")

        artifacts_dir = PROJECT_ROOT / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)

        feature_cols = list(df_enc.drop(columns=[target]).columns)

        with open(artifacts_dir / "feature_columns.json", "w") as f:
            json.dump(feature_cols, f)

        mlflow.log_text("\n".join(feature_cols),
                        artifact_file="feature_columns.txt")

        preprocessing_artifact = {
            "feature_columns": feature_cols,
            "target": target,
        }
        preprocessing_path = artifacts_dir / "preprocessing.pkl"
        joblib.dump(preprocessing_artifact, preprocessing_path)
        mlflow.log_artifact(str(preprocessing_path))
        print(
            f" Saved {len(feature_cols)} feature columns for serving consistency")

        print("Splitting data...")
        X = df_enc.drop(columns=[target])
        y = df_enc[target]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=args.test_size,
            stratify=y,                  # Preserve class proportions
            random_state=42              # Ensure consistent splits
        )
        print(
            f" Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")

        scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
        print(
            f" Class imbalance ratio: {scale_pos_weight:.2f} (applied to positive class)")

        print(" Training XGBoost model...")

        model = XGBClassifier(
            n_estimators=301,
            learning_rate=0.034,
            max_depth=7,
            subsample=0.95,
            colsample_bytree=0.98,
            n_jobs=-1,
            random_state=42,
            eval_metric="logloss",
            scale_pos_weight=scale_pos_weight
        )

        t0 = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - t0
        mlflow.log_metric("train_time", train_time)
        print(f" Model trained in {train_time:.2f} seconds")

        print(" Evaluating model performance...")

        t1 = time.time()
        proba = model.predict_proba(X_test)[:, 1]

        y_pred = (proba >= args.threshold).astype(int)
        pred_time = time.time() - t1
        mlflow.log_metric("pred_time", pred_time)

        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, proba)

        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1", f1)
        mlflow.log_metric("roc_auc", roc_auc)

        print(f" Model Performance:")
        print(f"   Precision: {precision:.3f} | Recall: {recall:.3f}")
        print(f"   F1 Score: {f1:.3f} | ROC AUC: {roc_auc:.3f}")

        print("Saving model to MLflow...")
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            skops_trusted_types=[
                "xgboost.core.Booster",
                "xgboost.sklearn.XGBClassifier",
            ],
        )
        print("Model saved to MLflow for serving pipeline")

        print(f"\n Performance Summary:")
        print(f"   Training time: {train_time:.2f}s")
        print(f"   Inference time: {pred_time:.4f}s")
        print(f"   Samples per second: {len(X_test)/pred_time:.0f}")

        print(f"\n Detailed Classification Report:")
        print(classification_report(y_test, y_pred, digits=3))
