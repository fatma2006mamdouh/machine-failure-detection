import math
import sys
from pathlib import Path
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "eval_xai"))

st.set_page_config(
    page_title="Machine Failure Detection",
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
    "Healthy example": ("M", [300.0, 310.0, 1500, 40.0, 100]),
    "Failure example": ("L", [300.0, 310.0, 1300, 70.0, 220])
}


def fill(kind, values):
    st.session_state["Type"] = kind
    for name, value in zip(LIMITS, values):
        st.session_state[name] = str(value)


for name, (_, _, example) in LIMITS.items():
    st.session_state.setdefault(name, str(example))
st.session_state.setdefault("Type", "M")
st.session_state.setdefault("dark", False)

# --- Top Navbar with Clean Crescent Moon / Sun Button ---
nav_l, nav_m, nav_r = st.columns([3.0, 6.0, 1.0], vertical_alignment="center")
with nav_l:
    st.markdown(
        '<div class="brand">MACHINE FAILURE<span class="dot">.</span></div>',
        unsafe_allow_html=True
    )
with nav_m:
    st.markdown(
        '<div class="nav-pill">'
        '<span>PREDICTIVE MAINTENANCE</span>'
        '<span class="sep">·</span>'
        '<span>AI4I 2020</span>'
        '<span class="sep">·</span>'
        '<span class="live-dot"></span><span>LIVE MODEL</span>'
        '</div>',
        unsafe_allow_html=True
    )
with nav_r:
    # Stylish icon-only circular button (Crescent Moon in Light Mode, Sun in Dark Mode)
    icon_label = "☀" if st.session_state["dark"] else "☾"
    if st.button(icon_label, key="theme_btn", help="Switch light / dark mode"):
        st.session_state["dark"] = not st.session_state["dark"]
        st.rerun()

dark = st.session_state["dark"]

# --- Editorial Design System ---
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
        --cursor: #f3f1eb;
        --cursor-ring: rgba(243, 241, 235, 0.45);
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
        --cursor: #141413;
        --cursor-ring: rgba(200, 75, 40, 0.45);
    """

st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {{ {palette} }}

html {{ scroll-behavior: smooth; }}

[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {{
    display: none !important;
}}
#MainMenu, footer {{ visibility: hidden; }}
[data-testid="stHeader"] {{
    background: transparent !important;
    height: 0.4rem !important;
}}

.stApp {{
    background-color: var(--bg);
    background-image:
        linear-gradient(to right, var(--grid) 1px, transparent 1px),
        linear-gradient(to bottom, var(--grid) 1px, transparent 1px);
    background-size: 48px 48px;
    color: var(--text);
    font-family: 'Inter', -apple-system, sans-serif;
    transition: background-color 0.35s ease, color 0.35s ease;
}}
.block-container {{
    max-width: 1180px;
    padding-top: 1.1rem;
    padding-bottom: 4rem;
}}

.stApp :is(h1, h2, h3, h4, p, label, span, li, summary, th, td) {{
    color: var(--text);
}}

/* Navbar */
.brand {{
    font-family: 'Inter', sans-serif;
    font-weight: 800;
    font-size: 1rem;
    letter-spacing: 0.14em;
    color: var(--text);
}}
.brand .dot {{ color: var(--accent); }}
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

/* Circular Moon / Sun theme button */
.st-key-theme_btn {{
    display: flex;
    justify-content: flex-end;
}}
.st-key-theme_btn button {{
    width: 40px !important;
    height: 40px !important;
    min-height: 40px !important;
    padding: 0 !important;
    border-radius: 50% !important;
    background: var(--bg-elevated) !important;
    border: 1px solid var(--border-strong) !important;
    color: var(--text) !important;
    font-size: 1.1rem !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    transition: transform 0.3s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.25s ease, background-color 0.3s ease !important;
}}
.st-key-theme_btn button:hover {{
    border-color: var(--accent) !important;
    color: var(--accent) !important;
    transform: rotate(18deg) scale(1.06) !important;
}}

/* Hero Section */
.hero {{
    margin: 22px 0 32px 0;
    padding: 40px 0 34px 0;
    border-top: 1px solid var(--border);
    border-bottom: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 28px;
    flex-wrap: wrap;
}}
.hero-kicker {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 12px;
}}
.hero h1 {{
    font-family: 'Inter', sans-serif;
    font-size: 3.35rem;
    font-weight: 700;
    line-height: 1.01;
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
.hero-right {{
    max-width: 390px;
}}
.hero-sub {{
    font-size: 0.96rem;
    line-height: 1.58;
    color: var(--text-muted);
    margin: 0 0 18px 0;
}}
.cta-link {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 11px 22px;
    border-radius: 999px;
    background: var(--accent);
    color: #ffffff !important;
    text-decoration: none !important;
    font-size: 0.88rem;
    font-weight: 600;
    transition: transform 0.2s ease, background-color 0.2s ease;
}}
.cta-link:hover {{
    background: var(--accent-hover);
    transform: translateY(-2px);
}}

/* Form Card */
[data-testid="stForm"] {{
    background: var(--bg-elevated);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 24px 26px;
    margin-bottom: 24px;
    transition: background-color 0.35s ease, border-color 0.35s ease;
}}
.section-label {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin: 6px 0 12px 0;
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
    transition: all 0.2s ease;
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
    transition: all 0.2s ease;
}}
.stApp [data-testid="stFormSubmitButton"] button:hover {{
    background: var(--accent-hover) !important;
    transform: translateY(-1px);
}}
.stApp [data-testid="stFormSubmitButton"] button :is(p, span, svg) {{
    color: #ffffff !important;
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
.verdict.good {{ background: var(--good-bg); border-color: var(--good-border); }}
.verdict.bad {{ background: var(--bad-bg); border-color: var(--bad-border); }}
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
.score-box {{ text-align: right; min-width: 140px; }}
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
.meter-wrap {{ margin: 14px 0 26px 0; }}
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

/* SHAP Cards */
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

/* Custom Smooth Cursor (Desktop) */
@media (pointer: fine) {{
    #neuron-dot {{
        position: fixed;
        top: 0; left: 0;
        width: 7px; height: 7px;
        border-radius: 50%;
        background: var(--cursor);
        pointer-events: none;
        z-index: 999999;
        transform: translate(-50%, -50%);
        transition: opacity 0.25s ease;
    }}
    #neuron-ring {{
        position: fixed;
        top: 0; left: 0;
        width: 34px; height: 34px;
        border-radius: 50%;
        border: 1.5px solid var(--cursor-ring);
        pointer-events: none;
        z-index: 999998;
        transform: translate(-50%, -50%);
        transition: width 0.22s ease, height 0.22s ease, border-color 0.22s ease, opacity 0.25s ease;
    }}
    #neuron-ring.hovering {{
        width: 52px;
        height: 52px;
        border-color: var(--accent);
    }}
}}

@keyframes rise {{ from {{ opacity: 0; transform: translateY(10px); }} to {{ opacity: 1; transform: none; }} }}
@keyframes grow {{ from {{ width: 0; }} }}
</style>""", unsafe_allow_html=True)

# --- Smooth Trailing Cursor Script (Injected into Parent Document) ---
components.html(
    """
    <script>
    (function() {
        const doc = window.parent.document;
        if (window.matchMedia("(pointer: coarse)").matches) return;

        let dot = doc.getElementById("neuron-dot");
        let ring = doc.getElementById("neuron-ring");
        if (!dot) {
            dot = doc.createElement("div");
            dot.id = "neuron-dot";
            doc.body.appendChild(dot);
        }
        if (!ring) {
            ring = doc.createElement("div");
            ring.id = "neuron-ring";
            doc.body.appendChild(ring);
        }

        if (window.parent.__neuronCursorBound) return;
        window.parent.__neuronCursorBound = true;

        let mx = window.parent.innerWidth / 2;
        let my = window.parent.innerHeight / 2;
        let rx = mx, ry = my;

        doc.addEventListener("mousemove", (e) => {
            mx = e.clientX;
            my = e.clientY;
            dot.style.left = mx + "px";
            dot.style.top = my + "px";
            const target = e.target.closest("button, a, input, select, [role='tab']");
            if (target) ring.classList.add("hovering");
            else ring.classList.remove("hovering");
        });

        doc.addEventListener("mouseleave", () => {
            dot.style.opacity = "0";
            ring.style.opacity = "0";
        });
        doc.addEventListener("mouseenter", () => {
            dot.style.opacity = "1";
            ring.style.opacity = "1";
        });

        function animate() {
            rx += (mx - rx) * 0.14;
            ry += (my - ry) * 0.14;
            ring.style.left = rx + "px";
            ring.style.top = ry + "px";
            window.parent.requestAnimationFrame(animate);
        }
        animate();
    })();
    </script>
    """,
    height=0,
    width=0
)

# --- Hero Header ---
st.markdown(
    '<div class="hero">'
    '<div>'
    '<div class="hero-kicker">(PREDICTIVE MAINTENANCE) · RANDOM FOREST + SHAP</div>'
    '<h1>Machine Failure<br><em>Detection.</em></h1>'
    '</div>'
    '<div class="hero-right">'
    '<p class="hero-sub">Check a machine from its sensor readings, evaluate the risk score, and inspect the exact features driving the prediction.</p>'
    '<a class="cta-link" href="#sensor-input">Enter sensor readings ↓</a>'
    '</div>'
    '</div>',
    unsafe_allow_html=True
)

# --- Input Section (Original Field Names Preserved) ---
st.markdown('<div id="sensor-input" class="section-label">01 / SENSOR READINGS</div>', unsafe_allow_html=True)

preset_l, preset_r, preset_sp = st.columns([1.6, 1.6, 6.8])
with preset_l:
    st.button("Healthy example", on_click=fill, args=EXAMPLES["Healthy example"], use_container_width=True)
with preset_r:
    st.button("Failure example", on_click=fill, args=EXAMPLES["Failure example"], use_container_width=True)

with st.form("inputs"):
    c1, c2, c3 = st.columns(3)
    raw = {}
    with c1:
        raw["Type"] = st.selectbox("Type", ["L", "M", "H"], key="Type")
        raw["Air temperature [K]"] = st.text_input("Air temperature [K]", key="Air temperature [K]", help="Allowed: 250 to 350")
    with c2:
        raw["Process temperature [K]"] = st.text_input("Process temperature [K]", key="Process temperature [K]", help="Allowed: 250 to 370")
        raw["Rotational speed [rpm]"] = st.text_input("Rotational speed [rpm]", key="Rotational speed [rpm]", help="Allowed: 500 to 4000")
    with c3:
        raw["Torque [Nm]"] = st.text_input("Torque [Nm]", key="Torque [Nm]", help="Allowed: 0 to 120")
        raw["Tool wear [min]"] = st.text_input("Tool wear [min]", key="Tool wear [min]", help="Allowed: 0 to 400")

    b_sp, b_col = st.columns([7.5, 2.5])
    with b_col:
        submitted = st.form_submit_button("Predict →", type="primary", use_container_width=True)

if submitted:
    st.session_state["last"] = dict(raw)

# --- Tabs ---
result_tab, global_tab, about_tab = st.tabs([
    "01 · Prediction",
    "02 · What matters most",
    "03 · About the model"
])

with result_tab:
    if "last" not in st.session_state:
        st.info("No prediction yet. Press **Predict →** above to check the machine.")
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
                kicker = "● FAILURE RISK DETECTED" if is_bad else "● NO FAILURE FLAGGED"
                title = "Failure risk detected" if is_bad else "No failure flagged"
                advice = (
                    "Suggested next step: inspect this machine before running it further."
                    if is_bad else
                    "This is not a guarantee: the model missed 27 of 71 failures in testing."
                )

                for column, name in zip(st.columns(5), LIMITS):
                    label, unit = name[:-1].split(" [")
                    column.metric(label, f"{row[name]:g} {unit}")

                st.markdown(
                    f'<div class="verdict {kind}">'
                    f'<div>'
                    f'<div class="verdict-kicker">{kicker}</div>'
                    f'<h2>{title}</h2>'
                    f'<p>{advice}</p>'
                    f'</div>'
                    f'<div class="score-box"><b>{score:.2f}</b><span>raw score, not a probability</span></div>'
                    f'</div>'
                    f'<div class="meter-wrap">'
                    f'<div class="meter"><i class="{kind}" style="width:{score * 100:.0f}%"></i><u></u></div>'
                    f'<div class="scale"><span>0</span><span>Failure above 0.50</span><span>1</span></div>'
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

                st.subheader("Why did the model decide this?")
                left, right = st.columns(2)
                left.markdown(
                    '<div class="group up"><h4>▲ Pushed the risk up</h4>'
                    + reasons(effects[effects >= 0.001].head(4))
                    + '</div>',
                    unsafe_allow_html=True
                )
                right.markdown(
                    '<div class="group down"><h4>▼ Pushed the risk down</h4>'
                    + reasons(effects[effects <= -0.001].head(4))
                    + '</div>',
                    unsafe_allow_html=True
                )
                st.caption(
                    "Longer bar means a stronger influence on this result. These show how the model decided, "
                    "not the proven cause of a fault."
                )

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
            st.columns([1, 6, 1])[1].image(str(image), use_container_width=True)
        else:
            st.info("Run evaluate_and_explain.py to generate the global plot.")

with about_tab:
    with st.container(border=True, key="about"):
        st.subheader("How well the model did in testing")
        for column, (label, value, meaning) in zip(st.columns(4), [
            ("Recall", "0.62", "Share of real failures it caught"),
            ("Precision", "0.92", "Share of its alarms that were right"),
            ("F1", "0.74", "Balance of recall and precision"),
            ("ROC-AUC", "0.94", "How well it ranks risky machines")
        ]):
            column.metric(label, value)
            column.caption(meaning)
        st.markdown("---")
        st.write(
            "Random Forest, scored on **2,000 held-out rows** of the synthetic **AI4I 2020** dataset. "
            "Scores are raw and not calibrated probabilities."
        )
