import math
import sys
from pathlib import Path
import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "eval_xai"))
st.set_page_config(page_title="Machine Failure Detection", page_icon=":material/precision_manufacturing:", layout="wide")

# White theme set from inside the app, so no config.toml is needed
THEME = {"base": "light", "primaryColor": "#1f2328", "backgroundColor": "#ffffff",
         "secondaryBackgroundColor": "#f6f6f4", "textColor": "#1f2328"}
if st.get_option("theme.base") != "light":
    for key, value in THEME.items():
        st._config.set_option(f"theme.{key}", value)
    st.rerun()

st.markdown("""<style>
.block-container {max-width:1180px; padding-top:3.5rem}
.head {border-bottom:3px solid #1f2328; padding-bottom:14px; margin-bottom:10px}
.head h1 {font-size:2rem; padding:0; margin:0} .head p {margin:6px 0 0; color:#5c6168}
[data-testid="stFormSubmitButton"] button {min-height:48px; font-size:1.05rem}
.verdict {border:1px solid #dcdcd8; border-left:8px solid; border-radius:6px; padding:18px 22px}
.verdict.bad {border-left-color:#c62828; background:#fdf3f2}
.verdict.good {border-left-color:#2e7d32; background:#f3f8f3}
.verdict h2 {padding:0; margin:0; font-size:1.5rem} .verdict p {margin:6px 0 0}
.score {margin-top:14px} .score b {font-size:2.4rem} .score span {margin-left:10px; color:#5c6168}
.meter {position:relative; height:10px; background:#e6e6e2; border-radius:2px}
.meter i, .bar i {display:block; height:100%; border-radius:2px}
.meter i.bad {background:#c62828} .meter i.good {background:#2e7d32}
.meter u {position:absolute; left:50%; top:-5px; width:2px; height:20px; background:#1f2328}
.scale {display:flex; justify-content:space-between; font-size:.8rem; color:#5c6168; margin-top:8px}
.group h4 {padding:0 0 4px; font-size:1rem; border-bottom:1px solid #dcdcd8}
.reason {margin:12px 0} .reason > div:first-child {display:flex; justify-content:space-between; gap:10px}
.reason em {font-style:normal; font-weight:700}
.bar {height:6px; margin-top:5px; background:#eeeeea}
.up .bar i {background:#c62828} .down .bar i {background:#2e7d32}
</style>
<div class="head"><h1>Machine Failure Detection</h1>
<p>Enter the machine's current sensor readings, then press <b>Check machine</b>.</p></div>""",
            unsafe_allow_html=True)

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

inputs, output = st.columns([2, 3], gap="large")

with inputs:
    st.subheader("Sensor readings")
    st.caption("Want to try it first? Load an example.")
    for column, (label, args) in zip(st.columns(2), EXAMPLES.items()):
        column.button(label, on_click=fill, args=args, width="stretch")
    with st.form("inputs"):
        raw = {"Type": st.selectbox("Type (product quality)", ["L", "M", "H"], key="Type",
                                    help="L = low, M = medium, H = high")}
        pair = None
        for i, (name, (lo, hi, _)) in enumerate(LIMITS.items()):
            if i % 2 == 0:
                pair = st.columns(2)
            raw[name] = pair[i % 2].text_input(name, key=name, help=f"Allowed: {lo} to {hi}")
        submitted = st.form_submit_button("Check machine", type="primary", width="stretch")

with output:
    result_tab, global_tab, about_tab = st.tabs(["Prediction", "What matters most", "About the model"])

with result_tab:
    if not submitted:
        st.info("No result yet. Fill in the readings and press Check machine.")
    else:
        row, errors = validate(raw)
        for message in errors:
            st.error(message)
        if not errors:
            try:
                with st.spinner("Analysing readings..."):
                    x = engineer(pd.DataFrame([row]))[FEATURES]
                    for c in FEATURES[1:]:
                        lo, hi = train[c].min(), train[c].max()
                        if not lo <= x[c].iloc[0] <= hi:
                            st.warning(f"{c} = {x[c].iloc[0]:g} is outside the training range "
                                       f"({lo:g} to {hi:g}). Treat the result as unreliable.")
                    z = prep.transform(x)
                    score = float(model.predict_proba(z)[0, 1])
                    values, base = shap_failure(model, z)
                effects = pd.Series(values[0], index=[k.split("__")[1] for k in prep.get_feature_names_out()])
                effects = effects.groupby(lambda k: "Product type" if k.startswith("Type_") else k).sum()
                effects = effects.reindex(effects.abs().sort_values(ascending=False).index)
                kind, title, advice = (("bad", "Failure risk detected", "Suggested next step: inspect this machine before running it further.")
                                       if score > 0.5 else
                                       ("good", "No failure flagged", "This is not a guarantee: the model missed 27 of 71 failures in testing."))
                st.markdown(f'<div class="verdict {kind}"><h2>{title}</h2><p>{advice}</p>'
                            f'<div class="score"><b>{score:.2f}</b><span>raw score, not a probability</span></div>'
                            f'<div class="meter"><i class="{kind}" style="width:{score * 100:.0f}%"></i><u></u></div>'
                            '<div class="scale"><span>0</span><span>Failure above 0.50</span><span>1</span></div></div>',
                            unsafe_allow_html=True)

                shown = {c: f"{x[c].iloc[0]:g}" for c in NUM}
                shown["Temperature Difference [K]"] = f'{x["Temperature Difference [K]"].iloc[0]:.1f}'
                shown["Mechanical Power Proxy"] = f'{x["Mechanical Power Proxy"].iloc[0]:,.0f}'
                shown["Product type"] = row["Type"]

                def reasons(items):
                    if items.empty:
                        return '<p>No notable factor.</p>'
                    top = effects.abs().max()
                    return "".join(f'<div class="reason"><div><span>{"Mechanical load (torque × speed)" if k == "Mechanical Power Proxy" else k}</span><em>{shown[k]}</em></div>'
                                   f'<div class="bar"><i style="width:{abs(v) / top * 100:.0f}%"></i></div></div>'
                                   for k, v in items.items())

                st.subheader("Why did the model decide this?")
                left, right = st.columns(2)
                left.markdown('<div class="group up"><h4>Pushed the risk up</h4>' + reasons(effects[effects >= 0.01].head(4))
                              + '</div>', unsafe_allow_html=True)
                right.markdown('<div class="group down"><h4>Pushed the risk down</h4>' + reasons(effects[effects <= -0.01].head(4))
                               + '</div>', unsafe_allow_html=True)
                st.caption("Longer bar means a stronger influence on this result. These show how the model decided, "
                           "not the proven cause of a fault.")
                with st.expander("Technical details (SHAP values)"):
                    st.write(f"Average score {base:.3f}, this input {score:.3f}.")
                    st.dataframe(effects.rename("SHAP effect").round(3), width="stretch")
            except Exception as e:
                st.error(f"Prediction failed for this input ({type(e).__name__}). Please check the values.")

with global_tab:
    image = HERE.parent / "eval_xai/outputs/shap_global.png"
    if image.exists():
        st.image(str(image), width="stretch")
    else:
        st.info("Run evaluate_and_explain.py to generate the global plot.")

with about_tab:
    for column, (label, value) in zip(st.columns(4), [("Recall", "0.62"), ("Precision", "0.92"),
                                                     ("F1", "0.74"), ("ROC-AUC", "0.94")]):
        column.metric(label, value, border=True)
    st.write("Random Forest, scored on 2,000 held-out rows of the synthetic AI4I 2020 dataset. "
             "Scores are raw and not calibrated probabilities.")
