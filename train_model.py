"""Compare four Iris classifiers, track their runs, and ship the winner."""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import mlflow
import mlflow.sklearn
from matplotlib.figure import Figure
from sklearn import metrics
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


APP_DIR = Path(__file__).resolve().parent / "app"
SEED = 42
REGISTRY_NAME = "IrisModel"
EXPERIMENT = "iris-model-zoo"


@dataclass
class Trial:
    label: str
    pipeline: Pipeline
    scores: dict[str, float]
    run_id: str
    uri: str


def candidates():
    """Keep scaling inside each pipeline to avoid fitting it on validation data."""
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=150, random_state=SEED),
        "Logistic Regression": LogisticRegression(max_iter=500, random_state=SEED),
        "SVM": SVC(probability=True, random_state=SEED),
        "KNN": KNeighborsClassifier(n_neighbors=5),
    }
    for label, model in models.items():
        scaler = "passthrough" if isinstance(model, RandomForestClassifier) else StandardScaler()
        yield label, Pipeline([("scale", scaler), ("estimator", model)])


def evaluate(model, features, actual):
    predicted = model.predict(features)
    report = metrics.classification_report(actual, predicted, output_dict=True)
    macro = report["macro avg"]
    scores = {
        "accuracy": report["accuracy"],
        "precision_macro": macro["precision"],
        "recall_macro": macro["recall"],
        "f1_macro": macro["f1-score"],
        "roc_auc_ovr_macro": metrics.roc_auc_score(
            actual, model.predict_proba(features), labels=model.classes_, multi_class="ovr"
        ),
    }
    mlflow.log_metrics(scores)
    mlflow.log_text(metrics.classification_report(actual, predicted), "classification_report.txt")
    figure = Figure(figsize=(5, 4), layout="constrained")
    metrics.ConfusionMatrixDisplay.from_predictions(
        actual, predicted, labels=model.classes_, ax=figure.subplots(), cmap="Blues", colorbar=False
    )
    mlflow.log_figure(figure, "confusion_matrix.png")
    return scores


def fit_trial(label, pipeline, train_x, train_y, valid_x, valid_y):
    with mlflow.start_run(run_name=label) as run:
        mlflow.set_tags({"dataset": "iris", "evaluated_on": "validation", "version": "v1.0.0"})
        mlflow.log_params({
            "model_name": label,
            "scaling": str(pipeline["scale"]),
            "split_seed": SEED,
            "train_size": len(train_y),
            "validation_size": len(valid_y),
        })
        mlflow.log_params(pipeline["estimator"].get_params(deep=False))
        pipeline.fit(train_x, train_y)
        scores = evaluate(pipeline, valid_x, valid_y)
        with TemporaryDirectory() as folder:
            artifact = Path(folder) / "model.joblib"
            joblib.dump(pipeline, artifact, compress=3)
            mlflow.log_artifact(str(artifact))
        logged = mlflow.sklearn.log_model(
            pipeline,
            name="model",
            input_example=train_x[:3],
            skops_trusted_types=[
                "sklearn.tree._tree.Tree",
                "sklearn.metrics._dist_metrics.EuclideanDistance64",
                "sklearn.neighbors._kd_tree.KDTree",
            ],
        )
        print(f"{label:<20}  F1 {scores['f1_macro']:.3f}  Accuracy {scores['accuracy']:.3f}")
        return Trial(label, pipeline, scores, run.info.run_id, logged.model_uri)


def publish(trial, validation_size):
    registered = mlflow.register_model(trial.uri, REGISTRY_NAME)
    metadata = {
        "best_model": trial.label,
        "version": "v1.0.0",
        "registry_version": int(registered.version),
        "mlflow_run_id": trial.run_id,
        "metrics": {key: round(float(value), 3) for key, value in trial.scores.items()},
        "validation_size": validation_size,
        "split_seed": SEED,
    }
    APP_DIR.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=APP_DIR) as folder:
        model_file = Path(folder) / "model.joblib"
        info_file = Path(folder) / "model_meta.json"
        joblib.dump(trial.pipeline, model_file, compress=3)
        example = joblib.load(model_file).predict([[5.1, 3.5, 1.4, 0.2]])[0]
        if example != "setosa":
            raise ValueError(f"Unexpected result for the setosa example: {example}")
        info_file.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        model_file.replace(APP_DIR / model_file.name)
        info_file.replace(APP_DIR / info_file.name)
    print(f"Registered {trial.label} as {REGISTRY_NAME} version {registered.version}")
    print(f"Run ID: {trial.run_id}  |  Example: {example}")


def main():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment(EXPERIMENT)
    iris = load_iris()
    labels = iris.target_names[iris.target]
    train_x, valid_x, train_y, valid_y = train_test_split(
        iris.data, labels, test_size=0.2, random_state=SEED, stratify=labels
    )
    trials = [
        fit_trial(name, model, train_x, train_y, valid_x, valid_y)
        for name, model in candidates()
    ]
    winner = max(trials, key=lambda trial: trial.scores["f1_macro"])
    publish(winner, len(valid_y))
    print(f"Winner: {winner.label} | F1-macro: {winner.scores['f1_macro']:.3f}")


if __name__ == "__main__":
    main()
