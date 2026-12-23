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
.verdict {display:flex; justify-content:space-between; align-items:center; gap:20px; flex-wrap:wrap; padding:22px 26px; border-radius:16px; border:2px solid; animation:rise .5s ease both}
.verdict.bad {border-color:#ef4444; background:rgba(239,68,68,.12)}
.verdict.good {border-color:#22c55e; background:rgba(34,197,94,.12)}
.verdict h2 {padding:0; margin:0} .verdict p {margin:6px 0 0}
.score {text-align:center} .score b {font-size:2.8rem; display:block; line-height:1.1} .score span {font-size:.8rem; opacity:.75}
.meter {position:relative; height:12px; margin-top:14px; border-radius:8px; background:rgba(128,128,128,.25)}
.meter i, .bar i {display:block; height:100%; border-radius:8px; animation:grow .9s ease both}
.meter i.bad {background:#ef4444} .meter i.good {background:#22c55e}
.meter u {position:absolute; left:50%; top:-4px; width:2px; height:20px; background:currentColor}
.scale {display:flex; justify-content:space-between; font-size:.8rem; opacity:.7; margin:6px 0 10px}
.group {border:1px solid rgba(128,128,128,.28); border-radius:14px; padding:14px 18px; animation:rise .7s ease both}
.group h4 {padding:0 0 8px}
.reason {margin:12px 0} .reason > div:first-child {display:flex; justify-content:space-between; gap:10px}
.reason em {font-style:normal; font-weight:700}
.bar {height:8px; margin-top:5px; border-radius:8px; background:rgba(128,128,128,.2)}
.up .bar i {background:#ef4444} .down .bar i {background:#38bdf8}
@keyframes grow {from {width:0}}
@media (prefers-reduced-motion: reduce) {* {animation:none !important; transition:none !important}}
</style>""", unsafe_allow_html=True)
uri = base64.b64encode(BANNER.encode()).decode()
st.markdown(f'<img class="banner" alt="Machine Failure Detection" src="data:image/svg+xml;base64,{uri}">',
            unsafe_allow_html=True)
steps = [("1. Enter readings", "Use the side panel, or load an example."),
         ("2. Press Predict", "The model checks the machine."),
         ("3. Read the result", "See the score and what affected it.")]
guide = st.empty()
guide.markdown('<div class="steps">' + "".join(f'<div class="step"><b>{t}</b>{d}</div>' for t, d in steps)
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
        headings = {"Air temperature [K]": ":material/thermostat: Temperatures",
                    "Rotational speed [rpm]": ":material/settings: Motion and wear"}
        for name, (lo, hi, _) in LIMITS.items():
            if name in headings:
                st.markdown(f"**{headings[name]}**")
            raw[name] = st.text_input(name, key=name, help=f"Allowed: {lo} to {hi}")
        submitted = st.form_submit_button("Predict", type="primary", width="stretch",
                                          icon=":material/analytics:")

result_tab, global_tab, about_tab = st.tabs(
    [":material/speed: Prediction", ":material/bar_chart: What matters most", ":material/info: About the model"])

if submitted:
    guide.empty()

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
                values, base = shap_failure(model, z)
                effects = pd.Series(values[0], index=[k.split("__")[1] for k in prep.get_feature_names_out()])
                effects = effects.groupby(lambda k: "Product type" if k.startswith("Type_") else k).sum()
                effects = effects.reindex(effects.abs().sort_values(ascending=False).index)
                failed = score > 0.5
                kind, title, advice = (("bad", "Failure risk detected", "Suggested next step: inspect this machine before running it further.")
                                       if failed else
                                       ("good", "No failure flagged", "This is not a guarantee: the model missed 27 of 71 failures in testing."))
                st.markdown(f'<div class="verdict {kind}"><div><h2>{title}</h2><p>{advice}</p></div>'
                            f'<div class="score"><b>{score:.2f}</b><span>raw score, not a probability</span></div></div>'
                            f'<div class="meter"><i class="{kind}" style="width:{score * 100:.0f}%"></i><u></u></div>'
                            '<div class="scale"><span>0</span><span>Failure above 0.50</span><span>1</span></div>',
                            unsafe_allow_html=True)

                shown = {c: f"{x[c].iloc[0]:g}" for c in NUM}
                shown["Temperature Difference [K]"] = f'{x["Temperature Difference [K]"].iloc[0]:.1f}'
                shown["Mechanical Power Proxy"] = f'{x["Mechanical Power Proxy"].iloc[0]:,.0f}'
                shown["Product type"] = row["Type"]


                def reasons(items):
                    if items.empty:
                        return '<p class="none">No notable factor.</p>'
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
                with st.expander("Technical details (SHAP values)", icon=":material/data_table:"):
                    st.write(f"Average score {base:.3f}, this input {score:.3f}.")
                    st.dataframe(effects.rename("SHAP effect").round(3), width="stretch")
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
