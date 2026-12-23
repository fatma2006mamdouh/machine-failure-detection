import math
import sys
from pathlib import Path
import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "eval_xai"))
st.set_page_config(page_title="Machine Failure Detection")
st.title("Machine Failure Detection")

# (hard minimum, hard maximum, example)
LIMITS = {"Air temperature [K]": (250, 350, 300.0), "Process temperature [K]": (250, 370, 310.0),
          "Rotational speed [rpm]": (500, 4000, 1500), "Torque [Nm]": (0, 120, 40.0),
          "Tool wear [min]": (0, 400, 100)}

try:
    from common import *

    @st.cache_resource
    def resources():
        model, prep = load()
        if list(prep.feature_names_in_) != FEATURES:
            raise ValueError("Preprocessor schema does not match the app.")
        return model, prep, split()[0]

    model, prep, train = resources()
except Exception as e:
    st.error(f"The app could not load the model files. Check the deployment. ({type(e).__name__}: {e})")
    st.stop()


def validate(raw):
    row, errors = {}, []
    if raw["Type"] not in ("L", "M", "H"):
        errors.append("Type must be L, M or H.")
    row["Type"] = raw["Type"]
    for name, (lo, hi, _) in LIMITS.items():
        text = str(raw[name]).strip()
        if not text:
            errors.append(f"{name} is missing.")
            continue
        try:
            value = float(text)
        except ValueError:
            errors.append(f"{name} must be a number, not '{text}'.")
            continue
        if not math.isfinite(value) or not lo <= value <= hi:
            errors.append(f"{name} must be between {lo} and {hi}.")
        row[name] = value
    return row, errors


with st.form("inputs"):
    raw = {"Type": st.selectbox("Type (product quality)", ["L", "M", "H"])}
    for name, (lo, hi, example) in LIMITS.items():
        raw[name] = st.text_input(f"{name}  ({lo} to {hi})", str(example))
    submitted = st.form_submit_button("Predict")

if submitted:
    row, errors = validate(raw)
    for message in errors:
        st.error(message)
    if not errors:
        try:
            x = engineer(pd.DataFrame([row]))[FEATURES]
            for c in FEATURES[1:]:
                lo, hi = train[c].min(), train[c].max()
                if not lo <= x[c].iloc[0] <= hi:
                    st.warning(f"{c} = {x[c].iloc[0]:g} is outside the training range "
                               f"({lo:g} to {hi:g}). Treat the result as unreliable.")
            z = prep.transform(x)
            score = model.predict_proba(z)[0, 1]
            if score > 0.5:
                st.error("Prediction: FAILURE")
            else:
                st.success("Prediction: no failure flagged")
            st.metric("Failure score (RAW, uncalibrated)", f"{score:.2f}")
            st.caption("Decision threshold 0.50. This is not a calibrated probability. "
                       "On the test set the model missed 27 of 71 failures, so "
                       "'no failure flagged' does not mean the machine is safe.")
            values, base = shap_failure(model, z)
            s = pd.Series(values[0], index=prep.get_feature_names_out())
            s = s.reindex(s.abs().sort_values(ascending=False).index)
            st.subheader("Why this score (local SHAP)")
            st.bar_chart(s, horizontal=True)
            st.write(f"Average score {base:.3f}, this input {score:.3f}. Largest effects:")
            for k, v in s.head(3).items():
                label = k.split("__")[1]
                shown = f"{x[label].iloc[0]:g}" if label in x else f"is {row['Type']}"
                st.write(f"- {label} ({shown}) {'raises' if v > 0 else 'lowers'} the score by {abs(v):.3f}")
        except Exception as e:
            st.error(f"Prediction failed for this input ({type(e).__name__}). Please check the values.")

st.subheader("Global feature importance")
image = HERE.parent / "eval_xai/outputs/shap_global.png"
if image.exists():
    st.image(str(image))
else:
    st.info("Run evaluate_and_explain.py to generate the global plot.")
