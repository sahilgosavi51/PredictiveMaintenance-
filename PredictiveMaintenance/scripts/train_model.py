from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.generate_dataset import generate_historical_telemetry
from src.ml.features import FEATURE_NAMES, SENSOR_COLUMNS, compute_batch_features


def evaluate_model(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.70) -> dict[str, object]:
    preds_at_threshold = (probs >= threshold).astype(int)
    preds_at_05 = (probs >= 0.50).astype(int)
    cm = confusion_matrix(y_true, preds_at_threshold)

    return {
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "threshold_0_70": {
            "precision": round(float(precision_score(y_true, preds_at_threshold, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, preds_at_threshold, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, preds_at_threshold, zero_division=0)), 4),
            "confusion_matrix": cm.tolist(),
        },
        "threshold_0_50": {
            "precision": round(float(precision_score(y_true, preds_at_05, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, preds_at_05, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, preds_at_05, zero_division=0)), 4),
        },
    }


def extract_sensor_importances(
    model_name: str,
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> dict[str, float]:
    clf = pipeline.named_steps["classifier"]
    if hasattr(clf, "feature_importances_"):
        raw_importances = np.asarray(clf.feature_importances_, dtype=np.float64)
    else:
        perm = permutation_importance(
            pipeline,
            X_test,
            y_test,
            n_repeats=5,
            random_state=42,
            scoring="average_precision",
            n_jobs=-1,
        )
        raw_importances = np.maximum(0.0, perm.importances_mean)

    feature_map = dict(zip(FEATURE_NAMES, raw_importances))
    sensor_scores: dict[str, float] = {}
    for sensor in SENSOR_COLUMNS:
        related = [
            feature_map.get(sensor, 0.0),
            feature_map.get(f"{sensor}_roll_mean", 0.0),
            feature_map.get(f"{sensor}_roll_std", 0.0),
            feature_map.get(f"{sensor}_delta", 0.0),
        ]
        sensor_scores[sensor] = float(sum(related))

    total = sum(sensor_scores.values()) or 1.0
    return {k: round(v / total, 4) for k, v in sensor_scores.items()}


def train_and_save(window_size: int = 10) -> None:
    data_path = ROOT_DIR / "data" / "historical_telemetry.csv"
    if not data_path.exists():
        data_path.parent.mkdir(parents=True, exist_ok=True)
        df = generate_historical_telemetry()
        df.to_csv(data_path, index=False)
    else:
        df = pd.read_csv(data_path)

    df = df.sort_values(["run_id", "cycle"]).reset_index(drop=True)
    X = compute_batch_features(df, group_col="run_id", order_col="cycle", window_size=window_size)
    y = df["failure_within_24h"].to_numpy(dtype=int)
    groups = df["run_id"].to_numpy()

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    candidates: dict[str, Pipeline] = {
        "RandomForestClassifier": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=220,
                        max_depth=14,
                        min_samples_leaf=4,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "HistGradientBoostingClassifier": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    HistGradientBoostingClassifier(
                        max_iter=200,
                        max_depth=8,
                        learning_rate=0.06,
                        min_samples_leaf=20,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
    }

    evaluations: dict[str, dict[str, object]] = {}
    best_name = ""
    best_pipeline: Pipeline | None = None
    best_pr_auc = -1.0

    for name, pipeline in candidates.items():
        pipeline.fit(X_train, y_train)
        probs = pipeline.predict_proba(X_test)[:, 1]
        metrics = evaluate_model(y_test, probs, threshold=0.70)
        evaluations[name] = metrics

        pr_auc = float(metrics["pr_auc"])  # type: ignore[arg-type]
        if pr_auc > best_pr_auc:
            best_pr_auc = pr_auc
            best_name = name
            best_pipeline = pipeline

    assert best_pipeline is not None

    # Compute healthy operating baseline statistics from non-failing training samples for drift detection.
    healthy_mask = y_train == 0
    baseline_stats: dict[str, dict[str, float]] = {}
    for sensor in SENSOR_COLUMNS:
        healthy_vals = X_train.loc[healthy_mask, sensor].dropna()
        baseline_stats[sensor] = {
            "mean": round(float(healthy_vals.mean()), 4),
            "std": round(float(max(healthy_vals.std(ddof=0), 1e-3)), 4),
            "median": round(float(healthy_vals.median()), 4),
        }

    sensor_importances = extract_sensor_importances(best_name, best_pipeline, X_test, y_test)

    artifact = {
        "model_name": best_name,
        "pipeline": best_pipeline,
        "feature_names": FEATURE_NAMES,
        "sensor_columns": list(SENSOR_COLUMNS),
        "window_size": window_size,
        "baseline_stats": baseline_stats,
        "sensor_importances": sensor_importances,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    artifacts_dir = ROOT_DIR / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifacts_dir / "model.joblib"
    metrics_path = artifacts_dir / "model_metrics.json"

    joblib.dump(artifact, model_path)

    metrics_payload = {
        "selected_model": best_name,
        "trained_at_utc": artifact["trained_at_utc"],
        "window_size": window_size,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_rate_test": round(float(y_test.mean()), 4),
        "evaluations": evaluations,
        "sensor_importances": sensor_importances,
        "baseline_stats": baseline_stats,
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print(f"Saved best model ({best_name}) -> {model_path}")
    print(f"Saved metrics -> {metrics_path}")
    print(json.dumps(metrics_payload["evaluations"], indent=2))


if __name__ == "__main__":
    train_and_save()
