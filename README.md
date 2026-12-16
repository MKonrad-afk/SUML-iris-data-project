# SUML Iris classifier


Enter four flower measurements in Streamlit to predict the Iris species. The app includes a trained support vector machine (SVM) that classified **29 of 30 validation samples** correctly. You can start making predictions without running a training server.

## Run locally

Use Python 3.11 or 3.12. Clone the project and create a virtual environment.

```bash
git clone https://github.com/MKonrad-afk/SUML-iris-data-project.git
cd SUML-iris-data-project
python3.13 -m venv .venv

```

Activate it with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` in macOS or Linux. Use `python3` to create the environment if your system requires it.

```bash
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Open [the app](http://localhost:8501), enter the measurements in centimeters and click **Predict**.

| Sepal length | Sepal width | Petal length | Petal width | Prediction |
|---:|---:|---:|---:|---|
| 5.1 | 3.5 | 1.4 | 0.2 | Setosa |
| 7.0 | 3.2 | 4.7 | 1.4 | Versicolor |
| 6.3 | 3.3 | 6.0 | 2.5 | Virginica |

## Model comparison

The training script uses the Iris dataset included with scikit-learn. A stratified split with seed 42 assigns 120 flowers to training and 30 to validation. Each pipeline fits its preprocessing on the training data. The highest macro F1 determines which model the app uses.

| Classifier | Accuracy | Macro F1 |
|---|---:|---:|
| **SVM** | **96.7%** | **0.967** |
| Logistic regression | 93.3% | 0.933 |
| K-nearest neighbors | 93.3% | 0.933 |
| Random forest | 90.0% | 0.900 |

These scores describe one validation split used for model selection. A separate test set would be needed to estimate performance independently.

## Track training in MLflow

Activate the environment in two terminals from the project directory. Start the server in the first terminal.

```bash
mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db
```

Run the comparison in the second terminal.

```bash
python3 train_model.py
```

Open [MLflow](http://localhost:5000) and select `iris-model-zoo`. Each of the four runs includes parameters, five metrics, a confusion matrix, a classification report and a model artifact. The script registers the winner as a new version of `IrisModel` and updates `app/model.joblib` and `app/model_meta.json`. Refresh the app to see the new results.

Your MLflow database is local. It lists runs created on your machine, so the bundled run ID will only appear in the app until you retrain.
## Run the app

```bash
streamlit run app/app.py
```

Open http://localhost:8501, enter 4 measurements in cm and click *Predict*.

Examples:

| Sepal length | Sepal width | Petal length | Petal width | Expected |
|---|---|---|---|---|
| 5.1 | 3.5 | 1.4 | 0.2 | Setosa |
| 7.0 | 3.2 | 4.7 | 1.4 | Versicolor |
| 6.3 | 3.3 | 6.0 | 2.5 | Virginica |

The bottom of the page shows which model is in use (version, model name, MLflow run ID, accuracy).

After training again, restart Streamlit (Ctrl + C, then run it again) so it loads the new model.
## Run with Docker

Build and start the app from the repository root.

```bash
docker build -t suml-iris .
docker run --rm -p 127.0.0.1:8501:8501 suml-iris
```

The container runs as an unprivileged user and only installs the dependencies in `app/requirements.txt`. Streamlit serves the application on [localhost:8501](http://localhost:8501).

## Tests and delivery

```bash
python -m pytest -q
```

The tests cover all three species, invalid measurements, the validation scores, the Streamlit form and the MLflow SQLite backend.

[GitHub Actions](https://github.com/MKonrad-afk/SUML-iris-data-project/actions) runs the tests, starts the Docker container, checks its health endpoint and makes a prediction inside it. Successful builds on `main` publish `ghcr.io/mkonrad-afk/suml-iris-data-project:latest`.
