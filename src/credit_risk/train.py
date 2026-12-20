"""Command-line training entry point for the CreditLens ML pipeline."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from credit_risk.config import TrainingConfig
from credit_risk.data import load_dataset, split_dataset
from credit_risk.features import CreditFeatureEngineer
from credit_risk.preprocessing import CreditRiskPreprocessor


def build_pipeline(scale_pos_weight: float, random_state: int) -> Pipeline:
    return Pipeline([
        ("feature_engineering", CreditFeatureEngineer()),
        ("preprocessing", CreditRiskPreprocessor()),
        ("classifier", XGBClassifier(
            objective="binary:logistic",
            eval_metric="auc",
            scale_pos_weight=scale_pos_weight,
            random_state=random_state,
            n_jobs=-1,
            tree_method="hist",
        )),
    ])


def run_training(data_path: str | Path, config: TrainingConfig) -> dict:
    X, y = load_dataset(data_path, config.target_column)
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X, y, config)

    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())
    scale_pos_weight = negative_count / positive_count
    pipeline = build_pipeline(scale_pos_weight, config.random_state)

    parameter_space = {
        "classifier__n_estimators": [300, 400, 500, 600, 700],
        "classifier__max_depth": [3, 4, 5, 6, 7],
        "classifier__learning_rate": [0.01, 0.03, 0.05, 0.08, 0.1],
        "classifier__subsample": [0.7, 0.8, 0.9, 1.0],
        "classifier__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "classifier__min_child_weight": [1, 5, 10],
        "classifier__gamma": [0, 0.1, 0.3, 0.5, 1],
        "classifier__reg_alpha": [0, 0.01, 0.1, 0.5, 1],
        "classifier__reg_lambda": [1, 2, 5, 10],
    }
    cv = StratifiedKFold(n_splits=config.cv_folds, shuffle=True, random_state=config.random_state)
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=parameter_space,
        n_iter=config.search_iterations,
        scoring="roc_auc",
        cv=cv,
        random_state=config.random_state,
        n_jobs=1,  # XGBoost itself uses all available cores.
        verbose=1,
        refit=True,
        return_train_score=True,
    )
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    validation_probabilities = best_model.predict_proba(X_val)[:, 1]
    thresholds = np.arange(0.10, 0.61, 0.05)
    threshold_scores = [
        (float(threshold), f1_score(y_val, validation_probabilities >= threshold, zero_division=0))
        for threshold in thresholds
    ]
    selected_threshold, _ = max(threshold_scores, key=lambda item: item[1])

    # The holdout test set is evaluated only after model and threshold selection.
    test_probabilities = best_model.predict_proba(X_test)[:, 1]
    test_predictions = (test_probabilities >= selected_threshold).astype(int)
    metrics = {
        "cv_roc_auc": float(search.best_score_),
        "validation_roc_auc": float(roc_auc_score(y_val, validation_probabilities)),
        "validation_pr_auc": float(average_precision_score(y_val, validation_probabilities)),
        "selected_threshold": selected_threshold,
        "test_roc_auc": float(roc_auc_score(y_test, test_probabilities)),
        "test_pr_auc": float(average_precision_score(y_test, test_probabilities)),
        "test_precision": float(precision_score(y_test, test_predictions, zero_division=0)),
        "test_recall": float(recall_score(y_test, test_predictions, zero_division=0)),
        "test_f1": float(f1_score(y_test, test_predictions, zero_division=0)),
        "best_params": search.best_params_,
        "scale_pos_weight": scale_pos_weight,
        "train_rows": int(len(X_train)),
        "validation_rows": int(len(X_val)),
        "test_rows": int(len(X_test)),
    }

    config.output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = config.output_dir / "credit_risk_pipeline.joblib"
    metrics_path = config.output_dir / "metrics.json"
    joblib.dump({"model": best_model, "threshold": selected_threshold, "metrics": metrics}, artifact_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(json.dumps(metrics, indent=2))
    print(f"Saved pipeline: {artifact_path}")
    print(f"Saved metrics: {metrics_path}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the CreditLens credit-risk model.")
    parser.add_argument("--data", default="data/application_train.csv", help="Path to application_train.csv")
    parser.add_argument("--output-dir", default="artifacts", help="Directory for model and metrics artifacts")
    parser.add_argument("--n-iter", type=int, default=10, help="RandomizedSearchCV iterations")
    parser.add_argument("--cv", type=int, default=3, help="Stratified CV folds")
    args = parser.parse_args()
    config = TrainingConfig(search_iterations=args.n_iter, cv_folds=args.cv, output_dir=Path(args.output_dir))
    run_training(args.data, config)


if __name__ == "__main__":
    main()
