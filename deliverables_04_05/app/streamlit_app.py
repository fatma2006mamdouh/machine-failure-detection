import math
import sys
from pathlib import Path
import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "eval_xai"))

st.set_page_config(
    page_title="FAULTLINE · Machine Failure Detection",
    page_icon=":material/precision_manufacturing:",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- Constants & Model Loading ---
LIMITS = {
    "Air temperature [K]": (250, 350, 300.0),
    "Process temperature [K]": (250, 370, 310.0),
    "Rotational speed [rpm]": (500, 4000, 1500),
    "Torque [Nm]": (0, 120, 40.0),
    "Tool wear [min]": (0, 400, 100)
}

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
    st.error(f"Could not load model files. ({type(e).__name__}: {e})")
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


EXAMPLES = {
    "Healthy": ("M", [300.0, 310.0, 1500, 40.0, 100]),
    "Failure": ("L", [300.0, 310.0, 1300, 70.0, 220])
}


def fill(kind, values):
    st.session_state["Type"] = kind
    for name, value in zip(LIMITS, values):
        st.session_state[name] = str(value)


for name, (_, _, example) in LIMITS.items():
    st.session_state.setdefault(name, str(example))
st.session_state.setdefault("Type", "M")
st.session_state.setdefault("dark", False)

# --- Top Navbar (No Sidebar!) ---
nav_l, nav_m, nav_r = st.columns([2.2, 5.8, 2.0], vertical_alignment="center")
with nav_l:
    st.markdown(
        '<div class="brand">FAULTLINE<span class="dot">.</span></div>',
        unsafe_allow_html=True
    )
with nav_m:
    st.markdown(
        '<div class="nav-pill">'
        '<span>LIVE DIAGNOSTICS</span>'
        '<span class="sep">·</span>'
        '<span>AI4I 2020</span>'
        '<span class="sep">·</span>'
        '<span class="live-dot"></span><span>MODEL READY</span>'
        '</div>',
        unsafe_allow_html=True
    )
with nav_r:
    dark = st.toggle(
        "Dark mode",
        key="dark",
        label_visibility="visible"
    )

# --- Editorial Design System (Light & Dark matching Neuron aesthetic) ---
if dark:
    palette = """
        --bg: #111110;
        --bg-elevated: #1a1917;
        --bg-input: #141311;
        --grid: rgba(255, 255, 255, 0.035);
        --border: #2a2926;
        --border-strong: #3d3b37;
        --text: #f3f1eb;
        --text-muted: #9e9b93;
        --accent: #d95d39;
        --accent-hover: #e56b48;
        --good: #34d399;
        --good-bg: rgba(16, 185, 129, 0.10);
        --good-border: rgba(52, 211, 153, 0.35);
        --bad: #f87171;
        --bad-bg: rgba(239, 68, 68, 0.12);
        --bad-border: rgba(248, 113, 113, 0.40);
        --bar-up: #d95d39;
        --bar-down: #6b8e78;
        --track: #262522;
    """
else:
    palette = """
        --bg: #f4f2ec;
        --bg-elevated: #fbfaf7;
        --bg-input: #ffffff;
        --grid: rgba(17, 17, 16, 0.045);
        --border: #dedbd2;
        --border-strong: #c8c4b8;
        --text: #141413;
        --text-muted: #66635b;
        --accent: #c84b28;
        --accent-hover: #b33f1f;
        --good: #1f6f50;
        --good-bg: #eef7f3;
        --good-border: #b7dccb;
        --bad: #b42318;
        --bad-bg: #fdf1ef;
        --bad-border: #f2c0ba;
        --bar-up: #c84b28;
        --bar-down: #2d5a4c;
        --track: #e6e3da;
    """

st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {{ {palette} }}

/* Hide default Streamlit sidebar & chrome */
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {{
    display: none !important;
}}
#MainMenu, footer {{ visibility: hidden; }}
[data-testid="stHeader"] {{
    background: transparent !important;
    height: 0.5rem !important;
}}

/* Global editorial background with subtle grid */
.stApp {{
    background-color: var(--bg);
    background-image:
        linear-gradient(to right, var(--grid) 1px, transparent 1px),
        linear-gradient(to bottom, var(--grid) 1px, transparent 1px);
    background-size: 48px 48px;
    color: var(--text);
    font-family: 'Inter', -apple-system, sans-serif;
    transition: background-color 0.25s ease, color 0.25s ease;
}}
.block-container {{
    max-width: 1180px;
    padding-top: 1.2rem;
    padding-bottom: 4rem;
}}

/* Typography */
.stApp :is(h1, h2, h3, h4, p, label, span, li, summary, th, td) {{
    color: var(--text);
}}
.brand {{
    font-family: 'Inter', sans-serif;
    font-weight: 800;
    font-size: 1.1rem;
    letter-spacing: 0.14em;
    color: var(--text);
}}
.brand .dot {{
    color: var(--accent);
}}
.nav-pill {{
    display: inline-flex;
    align-items: center;
    gap: 10px;
    padding: 7px 18px;
    border-radius: 999px;
    background: var(--bg-elevated);
    border: 1px solid var(--border);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.08em;
    color: var(--text-muted);
}}
.nav-pill .sep {{ opacity: 0.4; }}
.live-dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--good);
    display: inline-block;
}}

/* Hero Section */
.hero {{
    margin: 22px 0 28px 0;
    padding: 32px 0 24px 0;
    border-top: 1px solid var(--border);
    border-bottom: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 24px;
    flex-wrap: wrap;
}}
.hero-kicker {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 10px;
}}
.hero h1 {{
    font-family: 'Inter', sans-serif;
    font-size: 3.1rem;
    font-weight: 700;
    line-height: 1.02;
    letter-spacing: -0.03em;
    margin: 0 !important;
    padding: 0 !important;
    color: var(--text) !important;
}}
.hero h1 em {{
    font-family: 'Instrument Serif', Georgia, serif;
    font-style: italic;
    font-weight: 400;
    color: var(--accent);
}}
.hero-sub {{
    max-width: 380px;
    font-size: 0.96rem;
    line-height: 1.55;
    color: var(--text-muted);
    margin: 0;
}}

/* Inputs & Form Card */
[data-testid="stForm"] {{
    background: var(--bg-elevated);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 22px 24px;
    margin-bottom: 24px;
}}
.stApp :is([data-testid="stTextInputRootElement"], [data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div) {{
    background-color: var(--bg-input) !important;
    color: var(--text) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 10px !important;
}}
.stApp input {{
    color: var(--text) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.92rem !important;
}}
[data-baseweb="popover"] ul, [role="listbox"], [role="option"] {{
    background: var(--bg-elevated) !important;
    color: var(--text) !important;
}}

/* Buttons */
.stApp .stButton button {{
    background: var(--bg-elevated);
    border: 1px solid var(--border-strong);
    color: var(--text);
    border-radius: 999px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    font-weight: 500;
    min-height: 38px;
    padding: 0 18px;
    transition: all 0.18s ease;
}}
.stApp .stButton button:hover {{
    border-color: var(--accent);
    color: var(--accent);
}}
.stApp [data-testid="stFormSubmitButton"] button {{
    background: var(--accent) !important;
    border: 1px solid var(--accent) !important;
    color: #ffffff !important;
    border-radius: 999px;
    min-height: 44px;
    font-family: 'Inter', sans-serif;
    font-weight: 600;
    letter-spacing: 0.01em;
    transition: all 0.18s ease;
}}
.stApp [data-testid="stFormSubmitButton"] button:hover {{
    background: var(--accent-hover) !important;
    transform: translateY(-1px);
}}
.stApp [data-testid="stFormSubmitButton"] button :is(p, span, svg) {{
    color: #ffffff !important;
}}

/* Toggle */
[data-testid="stToggle"] label p {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    color: var(--text-muted) !important;
}}

/* Tabs */
.stApp [role="tablist"] {{
    border-bottom: 1px solid var(--border);
    gap: 16px;
    margin-bottom: 18px;
}}
.stApp [role="tab"] p {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-muted) !important;
}}
.stApp [role="tab"][aria-selected="true"] p {{
    color: var(--text) !important;
    font-weight: 700;
}}
.stApp [role="tab"][aria-selected="true"] {{
    border-bottom-color: var(--accent) !important;
}}

/* Verdict Banner */
.verdict {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 24px;
    flex-wrap: wrap;
    padding: 26px 30px;
    border-radius: 16px;
    border: 1px solid;
    margin-top: 16px;
    animation: rise 0.45s ease both;
}}
.verdict.good {{
    background: var(--good-bg);
    border-color: var(--good-border);
}}
.verdict.bad {{
    background: var(--bad-bg);
    border-color: var(--bad-border);
}}
.verdict-kicker {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-bottom: 6px;
}}
.verdict.good .verdict-kicker {{ color: var(--good); }}
.verdict.bad .verdict-kicker {{ color: var(--bad); }}
.verdict h2 {{
    font-family: 'Instrument Serif', Georgia, serif !important;
    font-size: 2.2rem !important;
    font-weight: 400 !important;
    line-height: 1.05 !important;
    margin: 0 !important;
    padding: 0 !important;
}}
.verdict.good h2 {{ color: var(--good) !important; }}
.verdict.bad h2 {{ color: var(--bad) !important; }}
.verdict p {{
    margin: 8px 0 0 0 !important;
    font-size: 0.94rem;
    color: var(--text-muted) !important;
}}
.score-box {{
    text-align: right;
    min-width: 140px;
}}
.score-box b {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 2.9rem;
    font-weight: 600;
    line-height: 1;
    display: block;
}}
.verdict.good .score-box b {{ color: var(--good); }}
.verdict.bad .score-box b {{ color: var(--bad); }}
.score-box span {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-muted);
}}

/* Meter */
.meter-wrap {{
    margin: 14px 0 26px 0;
}}
.meter {{
    position: relative;
    height: 10px;
    border-radius: 999px;
    background: var(--track);
}}
.meter i {{
    display: block;
    height: 100%;
    border-radius: 999px;
    animation: grow 0.8s cubic-bezier(0.22, 1, 0.36, 1) both;
}}
.meter i.bad {{ background: var(--bad); }}
.meter i.good {{ background: var(--good); }}
.meter u {{
    position: absolute;
    left: 50%;
    top: -5px;
    width: 2px;
    height: 20px;
    background: var(--text);
}}
.scale {{
    display: flex;
    justify-content: space-between;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: var(--text-muted);
    margin-top: 8px;
}}

/* SHAP Factor Cards */
.group {{
    background: var(--bg-elevated);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 20px 22px;
    height: 100%;
    animation: rise 0.45s ease both;
}}
.group h4 {{
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.78rem !important;
    font-weight: 700 !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    padding: 0 0 12px 0 !important;
    margin: 0 !important;
    border-bottom: 1px solid var(--border);
}}
.group.up h4 {{ color: var(--bar-up) !important; }}
.group.down h4 {{ color: var(--bar-down) !important; }}
.reason {{ margin: 14px 0; }}
.reason > div:first-child {{
    display: flex;
    justify-content: space-between;
    gap: 10px;
    font-size: 0.9rem;
}}
.reason em {{
    font-style: normal;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 600;
}}
.bar {{
    height: 6px;
    margin-top: 6px;
    border-radius: 999px;
    background: var(--track);
    overflow: hidden;
}}
.bar i {{
    display: block;
    height: 100%;
    border-radius: 999px;
    animation: grow 0.75s cubic-bezier(0.22, 1, 0.36, 1) both;
}}
.up .bar i {{ background: var(--bar-up); }}
.down .bar i {{ background: var(--bar-down); }}

/* Metrics & Panels */
[data-testid="stMetric"] {{
    background: var(--bg-elevated);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px 16px;
}}
[data-testid="stMetricLabel"] p {{
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.72rem !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-muted) !important;
}}
[data-testid="stMetricValue"] {{
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 1.5rem !important;
    font-weight: 600 !important;
}}
.st-key-plot, .st-key-about, [data-testid="stExpander"] details {{
    background: var(--bg-elevated) !important;
    border: 1px solid var(--border) !important;
    border-radius: 16px !important;
    padding: 22px !important;
}}
.st-key-plot img {{ border-radius: 10px; }}

@keyframes rise {{ from {{ opacity: 0; transform: translateY(10px); }} to {{ opacity: 1; transform: none; }} }}
@keyframes grow {{ from {{ width: 0; }} }}
</style>""", unsafe_allow_html=True)

# --- Hero Header ---
st.markdown(
    '<div class="hero">'
    '<div>'
    '<div class="hero-kicker">(PREDICTIVE MAINTENANCE) · RANDOM FOREST + SHAP</div>'
    '<h1>Machine Failure,<br><em>made visible.</em></h1>'
    '</div>'
    '<p class="hero-sub">Enter live sensor readings below to evaluate failure risk and inspect the exact features driving the model decision.</p>'
    '</div>',
    unsafe_allow_html=True
)

# --- Horizontal Input Panel (Replaces Sidebar) ---
preset_l, preset_r, preset_sp = st.columns([1.2, 1.2, 7.6])
with preset_l:
    st.button("Load healthy", on_click=fill, args=EXAMPLES["Healthy"], use_container_width=True)
with preset_r:
    st.button("Load failure", on_click=fill, args=EXAMPLES["Failure"], use_container_width=True)

with st.form("inputs"):
    c1, c2, c3 = st.columns(3)
    raw = {}
    with c1:
        raw["Type"] = st.selectbox("Product quality type", ["L", "M", "H"], key="Type")
        raw["Air temperature [K]"] = st.text_input("Air temperature [K]", key="Air temperature [K]", help="250 to 350")
    with c2:
        raw["Process temperature [K]"] = st.text_input("Process temperature [K]", key="Process temperature [K]", help="250 to 370")
        raw["Rotational speed [rpm]"] = st.text_input("Rotational speed [rpm]", key="Rotational speed [rpm]", help="500 to 4000")
    with c3:
        raw["Torque [Nm]"] = st.text_input("Torque [Nm]", key="Torque [Nm]", help="0 to 120")
        raw["Tool wear [min]"] = st.text_input("Tool wear [min]", key="Tool wear [min]", help="0 to 400")

    b_sp, b_col = st.columns([7.5, 2.5])
    with b_col:
        submitted = st.form_submit_button("Run diagnosis →", type="primary", use_container_width=True)

if submitted:
    st.session_state["last"] = dict(raw)

# --- Navigation Tabs ---
result_tab, global_tab, about_tab = st.tabs([
    "01 · Prediction",
    "02 · Global importance",
    "03 · About the model"
])

with result_tab:
    if "last" not in st.session_state:
        st.info("Press **Run diagnosis →** above to inspect the machine state.")
    else:
        row, errors = validate(st.session_state["last"])
        for message in errors:
            st.error(message)
        if not errors:
            try:
                with st.spinner("Evaluating sensor telemetry..."):
                    x = engineer(pd.DataFrame([row]))[FEATURES]
                    for c in FEATURES[1:]:
                        lo, hi = train[c].min(), train[c].max()
                        if not lo <= x[c].iloc[0] <= hi:
                            st.warning(
                                f"{c} = {x[c].iloc[0]:g} is outside the training range "
                                f"({lo:g} to {hi:g}). Treat the result as unreliable."
                            )
                    z = prep.transform(x)
                    score = float(model.predict_proba(z)[0, 1])
                    values, base = shap_failure(model, z)

                effects = pd.Series(values[0], index=[k.split("__")[1] for k in prep.get_feature_names_out()])
                effects = effects.groupby(lambda k: "Product type" if k.startswith("Type_") else k).sum()
                effects = effects.reindex(effects.abs().sort_values(ascending=False).index)

                is_bad = score > 0.5
                kind = "bad" if is_bad else "good"
                kicker = "● CRITICAL ALERT" if is_bad else "● NORMAL OPERATION"
                title = "Failure risk detected." if is_bad else "No failure flagged."
                advice = (
                    "Inspect this machine immediately before running it further."
                    if is_bad else
                    "This is not a guarantee: the model missed 27 of 71 failures in testing."
                )

                st.markdown(
                    f'<div class="verdict {kind}">'
                    f'<div>'
                    f'<div class="verdict-kicker">{kicker}</div>'
                    f'<h2>{title}</h2>'
                    f'<p>{advice}</p>'
                    f'</div>'
                    f'<div class="score-box"><b>{score:.2f}</b><span>Raw risk score</span></div>'
                    f'</div>'
                    f'<div class="meter-wrap">'
                    f'<div class="meter"><i class="{kind}" style="width:{score * 100:.0f}%"></i><u></u></div>'
                    f'<div class="scale"><span>0.00 SAFE</span><span>THRESHOLD 0.50</span><span>1.00 FAILURE</span></div>'
                    f'</div>',
                    unsafe_allow_html=True
                )

                shown = {c: f"{x[c].iloc[0]:g}" for c in NUM}
                shown["Temperature Difference [K]"] = f'{x["Temperature Difference [K]"].iloc[0]:.1f}'
                shown["Mechanical Power Proxy"] = f'{x["Mechanical Power Proxy"].iloc[0]:,.0f}'
                shown["Product type"] = row["Type"]

                def reasons(items):
                    if items.empty:
                        return '<p style="color:var(--text-muted); margin-top:12px;">No notable factor.</p>'
                    top = effects.abs().max()
                    return "".join(
                        f'<div class="reason">'
                        f'<div><span>{"Mechanical load (torque × speed)" if k == "Mechanical Power Proxy" else k}</span>'
                        f'<em>{shown[k]}</em></div>'
                        f'<div class="bar"><i style="width:{abs(v) / top * 100:.0f}%"></i></div>'
                        f'</div>'
                        for k, v in items.items()
                    )

                left, right = st.columns(2)
                left.markdown(
                    '<div class="group up"><h4>▲ Pushed risk up</h4>'
                    + reasons(effects[effects >= 0.001].head(4))
                    + '</div>',
                    unsafe_allow_html=True
                )
                right.markdown(
                    '<div class="group down"><h4>▼ Pushed risk down</h4>'
                    + reasons(effects[effects <= -0.001].head(4))
                    + '</div>',
                    unsafe_allow_html=True
                )
                st.caption(
                    "Longer bar indicates stronger influence on this prediction. "
                    "These reflect model behavior, not a proven physical cause."
                )

                with st.expander("Technical details (SHAP values)"):
                    st.write(f"Baseline score: **{base:.3f}** · Current input: **{score:.3f}**")
                    st.table(effects.rename("SHAP effect").map("{:.3f}".format))
            except Exception as e:
                st.error(f"Prediction failed ({type(e).__name__}). Please check your inputs.")

with global_tab:
    with st.container(border=True, key="plot"):
        st.subheader("Global feature importance")
        st.caption("Overall SHAP view across the evaluation dataset.")
        image = HERE.parent / "eval_xai/outputs/shap_global.png"
        if image.exists():
            st.columns([1, 6, 1])[1].image(str(image), use_container_width=True)
        else:
            st.info("Run evaluate_and_explain.py to generate the global plot.")

with about_tab:
    with st.container(border=True, key="about"):
        st.subheader("Model evaluation metrics")
        for column, (label, value, meaning) in zip(st.columns(4), [
            ("Recall", "0.62", "Share of real failures caught"),
            ("Precision", "0.92", "Share of alarms that were right"),
            ("F1 Score", "0.74", "Balance of recall & precision"),
            ("ROC-AUC", "0.94", "How well it ranks risky machines")
        ]):
            column.metric(label, value)
            column.caption(meaning)
        st.markdown("---")
        st.write(
            "Random Forest classifier scored on **2,000 held-out rows** of the synthetic **AI4I 2020** dataset. "
            "Scores are raw outputs and not calibrated probabilities."
        )
