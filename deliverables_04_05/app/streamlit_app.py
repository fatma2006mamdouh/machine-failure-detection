import base64
import math
import sys
import time
from pathlib import Path
import altair as alt
import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "eval_xai"))
st.set_page_config(page_title="Machine Failure Detection", page_icon=":material/precision_manufacturing:", layout="wide")
def gear(x, y, r, color, seconds, direction):
    teeth = "".join(f'<rect x="-7" y="{-r - 12}" width="14" height="16" rx="3" transform="rotate({a})"/>'
                    for a in range(0, 360, 36))
    return (f'<g transform="translate({x} {y})" fill="{color}"><g>{teeth}<circle r="{r}"/>'
            f'<circle r="{r * 0.4}" fill="#0f2747"/><animateTransform attributeName="transform" type="rotate" '
            f'from="0" to="{360 * direction}" dur="{seconds}s" repeatCount="indefinite"/></g></g>')


BANNER = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 260" font-family="Segoe UI,Arial,sans-serif">'
          '<defs><linearGradient id="g" x2="1" y2="1"><stop stop-color="#0b1b33"/>'
          '<stop offset="1" stop-color="#14406b"/></linearGradient></defs>'
          '<rect width="1200" height="260" rx="22" fill="url(#g)"/>'
          + gear(990, 115, 62, "#38bdf8", 12, 1) + gear(1096, 172, 40, "#f59e0b", 8, -1)
          + '<text x="56" y="105" font-size="44" font-weight="700" fill="#fff">Machine Failure Detection</text>'
          '<text x="56" y="148" font-size="22" fill="#b6cbe6">Check a machine from its sensor readings</text>'
          '<path d="M56 205H280l14-28 18 52 16-38 12 14H760" fill="none" stroke="#38bdf8" stroke-width="3" '
          'stroke-dasharray="900"><animate attributeName="stroke-dashoffset" values="900;0;0" dur="4s" '
          'repeatCount="indefinite"/></path></svg>')

st.markdown("""<style>
@keyframes rise {from {opacity:0; transform:translateY(18px)} to {opacity:1; transform:none}}
.block-container {max-width:1150px; padding-top:3.5rem}
.banner {width:100%; animation:rise .7s ease both}
.steps {display:flex; gap:14px; flex-wrap:wrap; margin:14px 0}
.step {flex:1; min-width:200px; padding:16px 18px; border-radius:14px; border:1px solid rgba(128,128,128,.28);
       animation:rise .7s ease both; transition:transform .2s, border-color .2s}
.step:hover {transform:translateY(-4px); border-color:#38bdf8}
.step b {display:block; color:#38bdf8; margin-bottom:4px}
[data-testid="stAlert"], [data-testid="stMetric"] {animation:rise .5s ease both}
.stButton button, [data-testid="stFormSubmitButton"] button {border-radius:10px; transition:transform .15s, box-shadow .15s}
.stButton button:hover, [data-testid="stFormSubmitButton"] button:hover {transform:translateY(-2px); box-shadow:0 6px 18px rgba(56,189,248,.3)}
[data-testid="stFormSubmitButton"] button {background:#0284c7; border-color:#0284c7; color:#fff}
@media (prefers-reduced-motion: reduce) {* {animation:none !important; transition:none !important}}
</style>""", unsafe_allow_html=True)
uri = base64.b64encode(BANNER.encode()).decode()
st.markdown(f'<img class="banner" alt="Machine Failure Detection" src="data:image/svg+xml;base64,{uri}">',
            unsafe_allow_html=True)
steps = [("1. Enter readings", "Use the side panel, or load an example."),
         ("2. Press Predict", "The model checks the machine."),
         ("3. Read the result", "See the score and what affected it.")]
st.markdown('<div class="steps">' + "".join(f'<div class="step"><b>{t}</b>{d}</div>' for t, d in steps)
            + '</div>', unsafe_allow_html=True)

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


EXAMPLES = {"Healthy example": ("M", [300.0, 310.0, 1500, 40.0, 100]),
            "Failure example": ("L", [300.0, 310.0, 1300, 70.0, 220])}


def fill(kind, values):
    st.session_state["Type"] = kind
    for name, value in zip(LIMITS, values):
        st.session_state[name] = str(value)


for name, (_, _, example) in LIMITS.items():
    st.session_state.setdefault(name, str(example))

with st.sidebar:
    st.header(":material/sensors: Sensor readings")
    for column, (label, args) in zip(st.columns(2), EXAMPLES.items()):
        column.button(label.split()[0], on_click=fill, args=args, width="stretch",
                      icon=":material/check_circle:" if label.startswith("Healthy") else ":material/warning:")
    with st.form("inputs"):
        raw = {"Type": st.selectbox("Type (product quality)", ["L", "M", "H"], key="Type")}
        for name, (lo, hi, _) in LIMITS.items():
            raw[name] = st.text_input(name, key=name, help=f"Allowed: {lo} to {hi}")
        submitted = st.form_submit_button("Predict", type="primary", width="stretch",
                                          icon=":material/analytics:")

result_tab, global_tab, about_tab = st.tabs(
    [":material/speed: Prediction", ":material/bar_chart: What matters most", ":material/info: About the model"])

with result_tab:
    if not submitted:
        st.info("No prediction yet. Press Predict in the side panel (top-left arrow on phones).")
    else:
        row, errors = validate(raw)
        for message in errors:
            st.error(message)
        if not errors:
            try:
                with st.spinner("Analysing readings..."):
                    time.sleep(0.6)
                x = engineer(pd.DataFrame([row]))[FEATURES]
                for c in FEATURES[1:]:
                    lo, hi = train[c].min(), train[c].max()
                    if not lo <= x[c].iloc[0] <= hi:
                        st.warning(f"{c} = {x[c].iloc[0]:g} is outside the training range "
                                   f"({lo:g} to {hi:g}). Treat the result as unreliable.")
                z = prep.transform(x)
                score = float(model.predict_proba(z)[0, 1])
                left, right = st.columns([2, 1])
                with left:
                    if score > 0.5:
                        st.error("### Prediction: FAILURE", icon=":material/error:")
                    else:
                        st.success("### Prediction: no failure flagged", icon=":material/verified:")
                    st.progress(score)
                    st.caption("Decision threshold 0.50. 'No failure flagged' does not mean safe: "
                               "the model missed 27 of 71 test failures.")
                right.metric("Failure score (RAW, uncalibrated)", f"{score:.2f}", border=True)
                values, base = shap_failure(model, z)
                s = pd.Series(values[0], index=prep.get_feature_names_out())
                s = s.reindex(s.abs().sort_values(ascending=False).index)
                s.index = [k.split("__")[1] for k in s.index]
                st.subheader("Why this score")
                d = s.rename_axis("Feature").reset_index(name="Effect")
                st.altair_chart(alt.Chart(d).mark_bar(cornerRadius=4).encode(
                    x=alt.X("Effect:Q", title="Effect on score"),
                    y=alt.Y("Feature:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
                    color=alt.condition("datum.Effect > 0", alt.value("#ef4444"), alt.value("#38bdf8")),
                    tooltip=["Feature", alt.Tooltip("Effect:Q", format=".3f")]), width="stretch")
                st.caption("Red raises the failure score, blue lowers it.")
                st.write(f"Average score {base:.3f}, this input {score:.3f}. Largest effects:")
                for k, v in s.head(3).items():
                    shown = f"{x[k].iloc[0]:g}" if k in x else f"is {row['Type']}"
                    st.write(f"- {k} ({shown}) {'raises' if v > 0 else 'lowers'} the score by {abs(v):.3f}")
            except Exception as e:
                st.error(f"Prediction failed for this input ({type(e).__name__}). Please check the values.")

with global_tab:
    image = HERE.parent / "eval_xai/outputs/shap_global.png"
    if image.exists():
        st.image(str(image), width=800)
    else:
        st.info("Run evaluate_and_explain.py to generate the global plot.")

with about_tab:
    for column, (label, value) in zip(st.columns(4), [("Recall", "0.62"), ("Precision", "0.92"),
                                                     ("F1", "0.74"), ("ROC-AUC", "0.94")]):
        column.metric(label, value, border=True)
    st.write("Random Forest, scored on 2,000 held-out rows of the synthetic AI4I 2020 dataset. "
             "Scores are raw and not calibrated probabilities.")
