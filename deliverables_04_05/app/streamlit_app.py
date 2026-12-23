import base64
import math
import sys
from pathlib import Path
import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "eval_xai"))
st.set_page_config(page_title="Machine Failure Detection", page_icon=":material/precision_manufacturing:", layout="wide")

# White theme set from inside the app, so no config.toml is needed
THEME = {"base": "light", "primaryColor": "#1d4ed8", "backgroundColor": "#ffffff",
         "secondaryBackgroundColor": "#f1f5fb", "textColor": "#172033"}
if any(st.get_option(f"theme.{k}") != v for k, v in THEME.items()):
    for key, value in THEME.items():
        st._config.set_option(f"theme.{key}", value)
    st.rerun()

def gear(x, y, r, color, seconds, direction):
    teeth = "".join(f'<rect x="-7" y="{-r - 12}" width="14" height="16" rx="3" transform="rotate({a})"/>'
                    for a in range(0, 360, 36))
    return (f'<g transform="translate({x} {y})" fill="{color}"><g>{teeth}<circle r="{r}"/>'
            f'<circle r="{r * 0.4}" fill="#1e40af"/><animateTransform attributeName="transform" type="rotate" '
            f'from="0" to="{360 * direction}" dur="{seconds}s" repeatCount="indefinite"/></g></g>')


BANNER = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 220" font-family="Segoe UI,Arial,sans-serif">'
          '<defs><linearGradient id="g" x2="1" y2="1"><stop stop-color="#1e3a8a"/>'
          '<stop offset="1" stop-color="#2563eb"/></linearGradient></defs>'
          '<rect width="1200" height="220" rx="16" fill="url(#g)"/>'
          + gear(990, 95, 56, "#93c5fd", 16, 1) + gear(1090, 148, 36, "#ffffff", 11, -1)
          + '<text x="48" y="92" font-size="42" font-weight="700" fill="#fff">Machine Failure Detection</text>'
          '<text x="48" y="132" font-size="21" fill="#dbeafe">Check a machine from its sensor readings</text>'
          '<path d="M48 178H280l14-24 18 44 16-32 12 12H760" fill="none" stroke="#bfdbfe" stroke-width="3"/></svg>')

st.markdown("""<style>
.stApp {background:#f6f8fc}
.block-container {max-width:1180px; padding-top:3.5rem}
[data-testid="stSidebar"] {background:#fff; border-right:1px solid #dbe3f0; border-top:5px solid #1d4ed8}
[data-testid="stForm"], [data-testid="stMetric"], .step, .group {background:#fff; border:1px solid #dbe3f0; border-radius:12px; box-shadow:0 2px 8px rgba(30,58,138,.06)}
.banner {width:100%}
.steps {display:flex; gap:14px; flex-wrap:wrap; margin:6px 0}
.step {flex:1; min-width:200px; padding:16px 18px; border-top:3px solid #2563eb}
.step b {display:block; color:#1d4ed8; margin-bottom:4px}
.stButton button, [data-testid="stFormSubmitButton"] button {border-radius:8px; min-height:44px}
.verdict {display:flex; justify-content:space-between; align-items:center; gap:20px; flex-wrap:wrap; padding:22px 26px; border-radius:14px; border:2px solid}
.verdict.bad {border-color:#dc2626; background:#fef2f2} .verdict.good {border-color:#16a34a; background:#f0fdf4}
.verdict h2 {padding:0; margin:0} .verdict p {margin:6px 0 0}
.score {text-align:center} .score b {font-size:2.8rem; display:block; line-height:1.1} .score span {font-size:.8rem; color:#526079}
.meter {position:relative; height:12px; margin-top:14px; border-radius:8px; background:#dbe3f0}
.meter i, .bar i {display:block; height:100%; border-radius:8px}
.meter i.bad {background:#dc2626} .meter i.good {background:#16a34a}
.meter u {position:absolute; left:50%; top:-4px; width:2px; height:20px; background:#172033}
.scale {display:flex; justify-content:space-between; font-size:.8rem; color:#526079; margin:6px 0 10px}
.group {padding:14px 18px} .group h4 {padding:0 0 8px}
.reason {margin:12px 0} .reason > div:first-child {display:flex; justify-content:space-between; gap:10px}
.reason em {font-style:normal; font-weight:700}
.bar {height:8px; margin-top:5px; border-radius:8px; background:#e8eef8}
.up .bar i {background:#c8605b} .down .bar i {background:#2563eb}
[data-testid="stMetric"] {padding:14px 16px; border-top:3px solid #2563eb}
[data-testid="stMetricValue"] {font-size:1.6rem}
[data-testid="stFormSubmitButton"] button {background:#1d4ed8; border-color:#1d4ed8; color:#fff}
[data-testid="stFormSubmitButton"] button:hover {background:#1e40af; transform:translateY(-2px); box-shadow:0 6px 16px rgba(29,78,216,.3)}
.verdict.good {background:#14532d; border-color:#14532d} .verdict.bad {background:#7f1d1d; border-color:#7f1d1d}
.verdict, .verdict h2, .verdict p, .verdict .score span {color:#fff}
.verdict > div:first-child {flex:1; min-width:230px}
.meter {margin-top:16px}
.group {min-height:100%}
.st-key-plot, .st-key-about {background:#fff; border-radius:14px; padding:22px; box-shadow:0 8px 24px rgba(30,58,138,.10)}
.st-key-plot img {border-radius:8px}
@keyframes rise {from {opacity:0; transform:translateY(12px)} to {opacity:1; transform:none}}
@keyframes grow {from {width:0}}
@keyframes shake {25% {transform:translateX(-5px)} 75% {transform:translateX(5px)}}
.verdict, .group, .step, [data-testid="stMetric"], .st-key-plot, .st-key-about {animation:rise .5s ease both}
.meter i, .bar i {animation:grow .8s ease both}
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
    dark = st.toggle(":material/dark_mode: Dark mode", key="dark")
    st.header(":material/sensors: Sensor readings")
    for column, (label, args) in zip(st.columns(2), EXAMPLES.items()):
        column.button(label.split()[0], on_click=fill, args=args, width="stretch",
                      icon=":material/check_circle:" if label.startswith("Healthy") else ":material/warning:")
    with st.form("inputs"):
        raw = {"Type": st.selectbox("Type (product quality)", ["L", "M", "H"], key="Type")}
        headings = {"Air temperature [K]": ":material/thermostat: Temperatures",
                    "Rotational speed [rpm]": ":material/settings: Motion and wear"}
        for i, (name, (lo, hi, _)) in enumerate(LIMITS.items()):
            if name in headings:
                st.markdown(f"**{headings[name]}**")
            raw[name] = st.container(key=f"field{i}").text_input(name, key=name, help=f"Allowed: {lo} to {hi}")
        submitted = st.form_submit_button("Predict", type="primary", width="stretch",
                                          icon=":material/analytics:")

st.markdown("""<style>
.stApp, [data-testid="stSidebar"], [data-testid="stForm"], .step, .group {transition:background-color .3s, border-color .3s}
.verdict.good {background:#e8f5ec; border:1px solid #9bcfab; border-left:8px solid #4c9a67}
.verdict.bad {background:#fcedec; border:1px solid #e8b4b0; border-left:8px solid #c8605b}
.stApp .verdict.good :is(h2,p,b,span) {color:#1c5434} .stApp .verdict.bad :is(h2,p,b,span) {color:#8a2c28}
.meter i.good {background:#4c9a67} .meter i.bad {background:#c8605b}
</style>""", unsafe_allow_html=True)

if dark:
    st.markdown("""<style>
.stApp, [data-testid="stHeader"] {background:#0f1624; color:#e5e9f2}
.stApp :is(h1,h2,h3,h4,p,label,li,summary,th,td,[data-testid="stMetricValue"]) {color:#e5e9f2}
[data-testid="stHeader"] :is(button,a,svg), [data-testid="stSidebar"] svg, [data-testid="stExpander"] svg {color:#e5e9f2}
[data-testid="stSidebar"] {background:#151e30; border-right-color:#2b3852}
.stApp :is([data-testid="stForm"],[data-testid="stMetric"],.step,.group,.st-key-plot,.st-key-about,[data-testid="stExpander"] details) {background:#182338; border-color:#2b3852}
.stApp :is([data-testid="stTextInputRootElement"],[data-baseweb="input"],[data-baseweb="base-input"],[data-baseweb="select"] > div,[data-testid="stSelectbox"] div:has(> input),input) {background-color:#0f1624; color:#e5e9f2; border-color:#3a4a6b}
[data-baseweb="popover"] ul, [role="listbox"], [role="option"] {background:#182338 !important; color:#e5e9f2 !important}
.stApp .stButton button {background:#182338; border-color:#3a4a6b}
.stApp [data-testid="stFormSubmitButton"] button p {color:#fff}
.stApp .stButton button :is(p,span) {color:#e5e9f2}
[data-testid="stTooltipIcon"] svg {stroke:#a7b3c9}
.stApp .step b, .stApp [role="tab"][aria-selected="true"] p {color:#7fb0ff}
.meter, .bar {background:#2b3852} .meter u {background:#e5e9f2}
.scale {color:#a7b3c9}
.verdict.good {background:#16281f; border-color:#35654a; border-left-color:#5fae7b}
.verdict.bad {background:#2c1c20; border-color:#70404a; border-left-color:#d0736e}
.stApp .verdict.good :is(h2,p,b,span) {color:#bfe3cb} .stApp .verdict.bad :is(h2,p,b,span) {color:#f0c3c0}
</style>""", unsafe_allow_html=True)

result_tab, global_tab, about_tab = st.tabs(
    [":material/speed: Prediction", ":material/bar_chart: What matters most", ":material/info: About the model"])

if submitted:
    st.session_state["last"] = dict(raw)
if "last" in st.session_state:
    guide.empty()
if submitted:
    for i, name in enumerate(LIMITS):
        problem = next((e for e in validate(raw)[1] if e.startswith(name)), None)
        if problem:
            note = "Please fill in this field" if not raw[name].strip() else "Please check this value"
            field = f".st-key-field{i}"
            st.markdown(f"<style>{field} {{animation:shake .35s ease 2}} {field} label p {{color:#ef4444 !important}} "
                        f'{field} [data-testid="stTextInputRootElement"] {{border:2px solid #dc2626 !important; background:#fef2f2}} '
                        f'{field}::after {{content:"{note}"; color:#dc2626; font-size:.8rem}}</style>',
                        unsafe_allow_html=True)

with result_tab:
    if "last" not in st.session_state:
        st.info("No prediction yet. Press Predict in the side panel (top-left arrow on phones).")
    else:
        row, errors = validate(st.session_state["last"])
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
                for column, name in zip(st.columns(5), LIMITS):
                    label, unit = name[:-1].split(" [")
                    column.metric(label, f"{row[name]:g} {unit}")
                st.markdown(f'<div class="verdict {kind}"><h2>{"⚠" if kind == "bad" else "✓"} {title}</h2><p>{advice}</p>'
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
                        return '<p>No notable factor.</p>'
                    top = effects.abs().max()
                    return "".join(f'<div class="reason"><div><span>{"Mechanical load (torque × speed)" if k == "Mechanical Power Proxy" else k}</span><em>{shown[k]}</em></div>'
                                   f'<div class="bar"><i style="width:{abs(v) / top * 100:.0f}%"></i></div></div>'
                                   for k, v in items.items())

                st.subheader("Why did the model decide this?")
                left, right = st.columns(2)
                left.markdown('<div class="group up"><h4>Pushed the risk up</h4>' + reasons(effects[effects >= 0.001].head(4))
                              + '</div>', unsafe_allow_html=True)
                right.markdown('<div class="group down"><h4>Pushed the risk down</h4>' + reasons(effects[effects <= -0.001].head(4))
                               + '</div>', unsafe_allow_html=True)
                st.caption("Longer bar means a stronger influence on this result. These show how the model decided, "
                           "not the proven cause of a fault.")
                with st.expander("Technical details (SHAP values)"):
                    st.write(f"Average score {base:.3f}, this input {score:.3f}.")
                    st.table(effects.rename("SHAP effect").map("{:.3f}".format))
            except Exception as e:
                st.error(f"Prediction failed for this input ({type(e).__name__}). Please check the values.")

with global_tab:
    with st.container(border=True, key="plot"):
        st.subheader("What matters most to the model")
        st.caption("Overall view across many machines, not only the one you just checked.")
        image = HERE.parent / "eval_xai/outputs/shap_global.png"
        if image.exists():
            st.columns([1, 6, 1])[1].image(str(image), width="stretch")
        else:
            st.info("Run evaluate_and_explain.py to generate the global plot.")

with about_tab:
    with st.container(border=True, key="about"):
        st.subheader("How well the model did in testing")
        for column, (label, value, meaning) in zip(st.columns(4), [
                ("Recall", "0.62", "Share of real failures it caught"),
                ("Precision", "0.92", "Share of its alarms that were right"),
                ("F1", "0.74", "Balance of recall and precision"),
                ("ROC-AUC", "0.94", "How well it ranks risky machines")]):
            column.metric(label, value, border=True)
            column.caption(meaning)
        st.write("Random Forest, scored on 2,000 held-out rows of the synthetic AI4I 2020 dataset. "
                 "Scores are raw and not calibrated probabilities.")
