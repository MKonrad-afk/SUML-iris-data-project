"""Streamlit entry point for the Iris classifier."""

import streamlit as st

from predict import metadata, predict


st.set_page_config(page_title="Iris species predictor", layout="centered")
st.title("Iris species predictor")
st.write("Measure one flower in centimeters to identify its species.")

with st.form("measurements"):
    sepal, petal = st.columns(2)
    with sepal:
        st.subheader("Sepal")
        sl = st.number_input("Sepal length (cm)", min_value=0.1, value=5.1, step=0.1)
        sw = st.number_input("Sepal width (cm)", min_value=0.1, value=3.5, step=0.1)
    with petal:
        st.subheader("Petal")
        pl = st.number_input("Petal length (cm)", min_value=0.1, value=1.4, step=0.1)
        pw = st.number_input("Petal width (cm)", min_value=0.1, value=0.2, step=0.1)
    submitted = st.form_submit_button("Predict", type="primary", width="stretch")

if submitted:
    try:
        label = predict([sl, sw, pl, pw])
    except ValueError as exc:
        st.error(str(exc))
    else:
        st.success(f"Predicted species: {label.capitalize()}")

st.divider()
info = metadata()
model, accuracy, f1 = st.columns(3)
model.metric("Best model", info["best_model"])
accuracy.metric("Validation accuracy", f"{info['metrics']['accuracy']:.1%}")
f1.metric("Macro F1", f"{info['metrics']['f1_macro']:.3f}")
st.caption(
    f"{info['version']} · IrisModel #{info['registry_version']} · "
    f"{info['validation_size']} validation samples"
)
st.caption(f"MLflow run ID: {info['mlflow_run_id']}")
st.link_button("Open local MLflow", "http://localhost:5000")
