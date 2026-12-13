"""Load the model packaged with the app and classify one flower."""

import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np


FOLDER = Path(__file__).resolve().parent
MODEL = FOLDER / "model.joblib"


def metadata():
    return json.loads((FOLDER / "model_meta.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _load_model(modified_ns):
    # A new timestamp invalidates the cache after a training run.
    return joblib.load(MODEL)


def predict(features):
    """Accept sepal length, sepal width, petal length and petal width in cm."""
    values = np.asarray(features, dtype=float)
    if values.shape != (4,) or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Enter four positive, finite measurements in centimeters.")
    model = _load_model(MODEL.stat().st_mtime_ns)
    return str(model.predict(values.reshape(1, 4))[0])
