from pathlib import Path

import pytest
from mlflow import MlflowClient
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from streamlit.testing.v1 import AppTest

from app.predict import metadata, predict


EXAMPLES = [
    ([5.1, 3.5, 1.4, 0.2], "setosa"),
    ([7.0, 3.2, 4.7, 1.4], "versicolor"),
    ([6.3, 3.3, 6.0, 2.5], "virginica"),
]


@pytest.mark.parametrize(("features", "species"), EXAMPLES)
def test_species(features, species):
    assert predict(features) == species


@pytest.mark.parametrize("features", [[1, 2, 3], [1, 2, 0, 3], [1, 2, 3, float("nan")]])
def test_invalid_measurements(features):
    with pytest.raises(ValueError):
        predict(features)


def test_validation_scores():
    iris = load_iris()
    labels = iris.target_names[iris.target]
    info = metadata()
    _, validation, _, actual = train_test_split(
        iris.data, labels, test_size=info["validation_size"],
        stratify=labels, random_state=info["split_seed"],
    )
    predicted = [predict(row) for row in validation]
    assert round(accuracy_score(actual, predicted), 3) == info["metrics"]["accuracy"]
    assert round(f1_score(actual, predicted, average="macro"), 3) == info["metrics"]["f1_macro"]


def test_streamlit_form(monkeypatch):
    folder = Path(__file__).resolve().parents[1] / "app"
    monkeypatch.syspath_prepend(str(folder))
    page = AppTest.from_file(str(folder / "app.py"), default_timeout=20).run()
    assert not page.exception and len(page.number_input) == 4
    for features, species in EXAMPLES:
        for field, value in zip(page.number_input, features):
            field.set_value(value)
        page.button[0].click().run()
        assert not page.exception
        assert page.success[0].value == f"Predicted species: {species.capitalize()}"


def test_tracking_database(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client = MlflowClient(tracking_uri="sqlite:///mlflow.db")
    experiment_id = client.create_experiment("iris-test")
    assert client.get_experiment(experiment_id).name == "iris-test"
