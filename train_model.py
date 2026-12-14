import json
import os
import tempfile
from pathlib import Path

import joblib
import matplotlib
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT_NAME = "iris-model-zoo"
REGISTERED_MODEL_NAME = "IrisModel"
PROJECT_VERSION = "v1.0.0"
RANDOM_STATE = 42

APP_DIR = Path(__file__).resolve().parent / "app"
BEST_MODEL_PATH = APP_DIR / "model.joblib"
MODEL_META_PATH = APP_DIR / "model_meta.json"


def build_candidates():
    """Return candidate classifiers and their model-specific parameter dicts."""
    return [
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=100,
                max_depth=5,
                random_state=RANDOM_STATE,
            ),
            {
                "model_type": "RandomForestClassifier",
                "n_estimators": 100,
                "max_depth": 5,
                "random_state": RANDOM_STATE,
                "scaling": False,
            },
        ),
        (
            "Logistic Regression",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "classifier",
                        LogisticRegression(
                            C=1.0,
                            max_iter=200,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            {
                "model_type": "LogisticRegression",
                "scaler": "StandardScaler",
                "C": 1.0,
                "max_iter": 200,
                "random_state": RANDOM_STATE,
            },
        ),
        (
            "SVM",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "classifier",
                        SVC(
                            C=1.0,
                            kernel="rbf",
                            probability=True,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            {
                "model_type": "SVC",
                "scaler": "StandardScaler",
                "C": 1.0,
                "kernel": "rbf",
                "probability": True,
                "random_state": RANDOM_STATE,
            },
        ),
        (
            "KNN",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "classifier",
                        KNeighborsClassifier(
                            n_neighbors=5,
                            weights="uniform",
                            metric="minkowski",
                        ),
                    ),
                ]
            ),
            {
                "model_type": "KNeighborsClassifier",
                "scaler": "StandardScaler",
                "n_neighbors": 5,
                "weights": "uniform",
                "metric": "minkowski",
            },
        ),
    ]


def slugify(name):
    """Create a filesystem-safe slug for a model name."""
    return name.lower().replace(" ", "_")


def evaluate_model(model, X_val, y_val):
    """Compute validation metrics and return (metrics_dict, y_pred, roc_auc_calculated)."""
    y_pred = model.predict(X_val)
    metrics = {
        "accuracy": float(accuracy_score(y_val, y_pred)),
        "f1_macro": float(f1_score(y_val, y_pred, average="macro")),
        "precision_macro": float(
            precision_score(y_val, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_val, y_pred, average="macro", zero_division=0)
        ),
    }

    roc_auc_calculated = False
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_val)
        metrics["roc_auc_ovr_macro"] = float(
            roc_auc_score(y_val, y_proba, multi_class="ovr", average="macro")
        )
        roc_auc_calculated = True

    return metrics, y_pred, roc_auc_calculated


def log_run_artifacts(model_name, model, y_val, y_pred, target_names, X_sample):
    """Create and log confusion matrix, classification report, joblib, and MLflow model."""
    slug = slugify(model_name)
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)

        cm = confusion_matrix(y_val, y_pred)
        fig, ax = plt.subplots(figsize=(5, 4))
        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=target_names,
        )
        disp.plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"{model_name} - Validation Confusion Matrix")
        fig.tight_layout()
        cm_path = tmp_path / f"{slug}_confusion_matrix.png"
        fig.savefig(cm_path, dpi=150)
        plt.close(fig)
        mlflow.log_artifact(str(cm_path))

        report_text = classification_report(
            y_val,
            y_pred,
            target_names=target_names,
            digits=4,
            zero_division=0,
        )
        report_path = tmp_path / f"{slug}_classification_report.txt"
        report_path.write_text(report_text, encoding="utf-8")
        mlflow.log_artifact(str(report_path))

        joblib_path = tmp_path / f"{slug}_model.joblib"
        joblib.dump(model, joblib_path)
        mlflow.log_artifact(str(joblib_path))

    model_info = mlflow.sklearn.log_model(
        sk_model=model,
        name="model",
        input_example=X_sample,
        skops_trusted_types=[
            "sklearn.tree._tree.Tree",
            "sklearn.metrics._dist_metrics.EuclideanDistance64",
            "sklearn.neighbors._kd_tree.KDTree",
        ],
    )
    return model_info.model_uri


def select_best_run(run_records):
    """Return the run record with the highest F1-macro score (with deterministic tie-breakers)."""
    return max(
        run_records,
        key=lambda r: (
            r["metrics"]["f1_macro"],
            r["metrics"]["accuracy"],
            r["metrics"].get("roc_auc_ovr_macro", -1.0),
        ),
    )


def save_winner_artifacts(winner, registered_version, X_val, y_val_pred):
    """Save app/model.joblib and app/model_meta.json, then verify reload and prediction."""
    APP_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(winner["model"], BEST_MODEL_PATH)

    meta = {
        "best_model": winner["name"],
        "metrics": {k: round(v, 6) for k, v in winner["metrics"].items()},
        "mlflow_run_id": winner["run_id"],
        "version": PROJECT_VERSION,
        "registered_model_name": REGISTERED_MODEL_NAME,
        "registered_model_version": str(registered_version),
        "evaluation_split": "validation",
    }
    MODEL_META_PATH.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    loaded_model = joblib.load(BEST_MODEL_PATH)
    reloaded_preds = loaded_model.predict(X_val)
    if not (reloaded_preds == y_val_pred).all():
        raise RuntimeError(
            "Reloaded app/model.joblib predictions do not match the winning model."
        )

    sample_pred = loaded_model.predict([[5.1, 3.5, 1.4, 0.2]])
    if len(sample_pred) != 1:
        raise RuntimeError("Reloaded app/model.joblib failed single-sample prediction.")


def main():
    iris = load_iris()
    X, y = iris.data, iris.target
    target_names = [str(name).capitalize() for name in iris.target_names]

    # Reserve 20% as a held-out test set for post-selection assessment only;
    # split the remaining 80% into 60% training and 20% validation for model comparison.
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y_train_val,
    )

    print("Dataset split (stratified, random_state=42):")
    print(f"  Train:      {len(X_train)} samples (60%)")
    print(f"  Validation: {len(X_val)} samples (20%)  <-- used for model comparison & selection")
    print(f"  Test:       {len(X_test)} samples (20%)  <-- reserved for final post-selection check\n")

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    run_records = []
    for model_name, model, params in build_candidates():
        with mlflow.start_run(run_name=model_name) as run:
            mlflow.log_params(params)
            mlflow.set_tags(
                {
                    "version": PROJECT_VERSION,
                    "model_name": model_name,
                    "dataset": "iris",
                    "evaluation_split": "validation",
                }
            )

            model.fit(X_train, y_train)
            metrics, y_val_pred, roc_auc_calculated = evaluate_model(model, X_val, y_val)
            mlflow.log_metrics(metrics)
            mlflow.set_tag(
                "roc_auc_status",
                "calculated" if roc_auc_calculated else "not_calculated",
            )

            model_uri = log_run_artifacts(
                model_name=model_name,
                model=model,
                y_val=y_val,
                y_pred=y_val_pred,
                target_names=target_names,
                X_sample=X_train[:2],
            )

            run_records.append(
                {
                    "name": model_name,
                    "model": model,
                    "metrics": metrics,
                    "y_val_pred": y_val_pred,
                    "run_id": run.info.run_id,
                    "model_uri": model_uri,
                }
            )

    print("Validation Results:")
    print(f"{'Model':<22} | {'F1-macro':<9} | {'Accuracy':<9} | {'ROC-AUC':<9} | Run ID")
    print("-" * 88)
    for rec in run_records:
        m = rec["metrics"]
        roc_str = f"{m['roc_auc_ovr_macro']:.4f}" if "roc_auc_ovr_macro" in m else "N/A"
        print(
            f"{rec['name']:<22} | {m['f1_macro']:<9.4f} | {m['accuracy']:<9.4f} | "
            f"{roc_str:<9} | {rec['run_id']}"
        )

    winner = select_best_run(run_records)
    registered = mlflow.register_model(
        model_uri=winner["model_uri"],
        name=REGISTERED_MODEL_NAME,
    )
    save_winner_artifacts(
        winner=winner,
        registered_version=registered.version,
        X_val=X_val,
        y_val_pred=winner["y_val_pred"],
    )

    y_test_pred = winner["model"].predict(X_test)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    test_f1_macro = f1_score(y_test, y_test_pred, average="macro")

    print("\nSelected Winner:")
    print(f"  Best model:       {winner['name']}")
    print(f"  Validation F1:    {winner['metrics']['f1_macro']:.4f}")
    print(f"  Validation Acc:   {winner['metrics']['accuracy']:.4f}")
    print(f"  MLflow run ID:    {winner['run_id']}")
    print(f"  Registered model: {REGISTERED_MODEL_NAME} (Version {registered.version})")
    print(f"  Saved model:      {BEST_MODEL_PATH}")
    print(f"  Saved metadata:   {MODEL_META_PATH}")
    print(
        f"  Final held-out test assessment -> Accuracy: {test_accuracy:.4f}, "
        f"F1-macro: {test_f1_macro:.4f}"
    )


if __name__ == "__main__":
    main()
