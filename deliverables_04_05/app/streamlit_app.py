import base64
import math
import sys
from pathlib import Path
import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "eval_xai"))

st.set_page_config(
    page_title="Machine Failure Detection",
    page_icon=":material/precision_manufacturing:",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Light theme base inside Streamlit config
THEME = {
    "base": "light",
    "primaryColor": "#2563eb",
    "backgroundColor": "#f8fafc",
    "secondaryBackgroundColor": "#ffffff",
    "textColor": "#0f172a"
}
if any(st.get_option(f"theme.{k}") != v for k, v in THEME.items()):
    for key, value in THEME.items():
        st._config.set_option(f"theme.{key}", value)
    st.rerun()


def gear(x, y, r, color, seconds, direction):
    teeth = "".join(
        f'<rect x="-7" y="{-r - 12}" width="14" height="16" rx="3" transform="rotate({a})"/>'
        for a in range(0, 360, 36)
    )
    return (
        f'<g transform="translate({x} {y})" fill="{color}" opacity="0.9"><g>{teeth}<circle r="{r}"/>'
        f'<circle r="{r * 0.42}" fill="#0f172a"/><animateTransform attributeName="transform" type="rotate" '
        f'from="0" to="{360 * direction}" dur="{seconds}s" repeatCount="indefinite"/></g></g>'
    )


BANNER = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 200" font-family="Segoe UI, system-ui, -apple-system, sans-serif">'
    '<defs>'
    '<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0%" stop-color="#0f172a"/>'
    '<stop offset="55%" stop-color="#1e3a8a"/>'
    '<stop offset="100%" stop-color="#1d4ed8"/>'
    '</linearGradient>'
    '<linearGradient id="line" x1="0" y1="0" x2="1" y2="0">'
    '<stop offset="0%" stop-color="#60a5fa" stop-opacity="0.2"/>'
    '<stop offset="50%" stop-color="#93c5fd" stop-opacity="0.9"/>'
    '<stop offset="100%" stop-color="#38bdf8" stop-opacity="0.1"/>'
    '</linearGradient>'
    '</defs>'
    '<rect width="1200" height="200" rx="16" fill="url(#bg)"/>'
    + gear(990, 92, 54, "#60a5fa", 18, 1)
    + gear(1088, 142, 34, "#e2e8f0", 12, -1)
    + '<rect x="48" y="34" width="136" height="24" rx="12" fill="rgba(59,130,246,0.28)" stroke="rgba(147,197,253,0.4)"/>'
    '<text x="116" y="50" text-anchor="middle" font-size="11" font-weight="600" letter-spacing="1" fill="#bfdbfe">LIVE DIAGNOSTICS</text>'
    '<text x="48" y="102" font-size="40" font-weight="800" fill="#ffffff" letter-spacing="-0.5">Machine Failure Detection</text>'
    '<text x="48" y="136" font-size="18" fill="#cbd5e1">Real-time predictive maintenance &amp; SHAP explainability</text>'
    '<path d="M48 168 H290 l14-20 16 36 14-26 10 10 H820" fill="none" stroke="url(#line)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>'
    '</svg>'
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

# --- Sidebar ---
with st.sidebar:
    dark = st.toggle(":material/dark_mode: Dark mode", key="dark")
    st.markdown("---")
    st.header(":material/sensors: Sensor readings")
    st.caption("Load a quick preset or enter custom values:")
    for column, (label, args) in zip(st.columns(2), EXAMPLES.items()):
        column.button(
            label.split()[0],
            on_click=fill,
            args=args,
            use_container_width=True,
            icon=":material/check_circle:" if label.startswith("Healthy") else ":material/warning:"
        )
    with st.form("inputs", border=False):
        raw = {"Type": st.selectbox("Type (product quality)", ["L", "M", "H"], key="Type")}
        headings = {
            "Air temperature [K]": ":material/thermostat: Temperatures",
            "Rotational speed [rpm]": ":material/settings: Motion and wear"
        }
        for i, (name, (lo, hi, _)) in enumerate(LIMITS.items()):
            if name in headings:
                st.markdown(f"<div class='side-group'>{headings[name]}</div>", unsafe_allow_html=True)
            raw[name] = st.container(key=f"field{i}").text_input(name, key=name, help=f"Allowed: {lo} to {hi}")
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        submitted = st.form_submit_button(
            "Run Prediction",
            type="primary",
            use_container_width=True,
            icon=":material/analytics:"
        )

# --- Unified Theme & CSS System ---
if dark:
    palette = """
        --bg-app: #0b1120;
        --bg-sidebar: #0f172a;
        --bg-card: #111827;
        --bg-input: #0b1120;
        --border: #1e293b;
        --border-strong: #334155;
        --text-main: #f1f5f9;
        --text-muted: #94a3b8;
        --accent: #3b82f6;
        --accent-soft: #1e3a8a;
        --shadow: 0 4px 20px rgba(0, 0, 0, 0.35);
        --track: #1e293b;
        --marker: #f8fafc;
        /* Verdict Good */
        --good-bg: rgba(16, 185, 129, 0.12);
        --good-border: rgba(16, 185, 129, 0.4);
        --good-accent: #10b981;
        --good-text: #a7f3d0;
        --good-title: #34d399;
        /* Verdict Bad */
        --bad-bg: rgba(239, 68, 68, 0.14);
        --bad-border: rgba(239, 68, 68, 0.45);
        --bad-accent: #ef4444;
        --bad-text: #fecaca;
        --bad-title: #f87171;
        /* Bars */
        --bar-up: #ef4444;
        --bar-down: #3b82f6;
    """
else:
    palette = """
        --bg-app: #f4f7fb;
        --bg-sidebar: #ffffff;
        --bg-card: #ffffff;
        --bg-input: #f8fafc;
        --border: #e2e8f0;
        --border-strong: #cbd5e1;
        --text-main: #0f172a;
        --text-muted: #64748b;
        --accent: #2563eb;
        --accent-soft: #eff6ff;
        --shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
        --track: #e2e8f0;
        --marker: #0f172a;
        /* Verdict Good */
        --good-bg: #ecfdf5;
        --good-border: #a7f3d0;
        --good-accent: #059669;
        --good-text: #065f46;
        --good-title: #047857;
        /* Verdict Bad */
        --bad-bg: #fef2f2;
        --bad-border: #fecaca;
        --bad-accent: #dc2626;
        --bad-text: #991b1b;
        --bad-title: #b91c1c;
        /* Bars */
        --bar-up: #dc2626;
        --bar-down: #2563eb;
    """

st.markdown(f"""<style>
:root {{ {palette} }}

.stApp, [data-testid="stHeader"] {{
    background: var(--bg-app);
    color: var(--text-main);
    transition: background-color 0.25s ease, color 0.25s ease;
}}
.block-container {{
    max-width: 1200px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}}

/* Typography overrides */
.stApp :is(h1, h2, h3, h4, p, label, li, summary, th, td, [data-testid="stMetricValue"], [data-testid="stMetricLabel"]) {{
    color: var(--text-main) !important;
}}
.stApp [data-testid="stCaptionContainer"] p, .side-cap {{
    color: var(--text-muted) !important;
}}
[data-testid="stHeader"] :is(button, a, svg),
[data-testid="stSidebar"] svg,
[data-testid="stExpander"] svg {{
    color: var(--text-main);
}}

/* Sidebar */
[data-testid="stSidebar"] {{
    background: var(--bg-sidebar);
    border-right: 1px solid var(--border);
}}
.side-group {{
    font-size: 0.85rem;
    font-weight: 700;
    color: var(--accent);
    margin: 14px 0 6px 0;
    padding-bottom: 4px;
    border-bottom: 1px solid var(--border);
}}

/* Inputs & Buttons */
.stApp :is([data-testid="stTextInputRootElement"], [data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div) {{
    background-color: var(--bg-input) !important;
    color: var(--text-main) !important;
    border-color: var(--border-strong) !important;
    border-radius: 8px !important;
}}
.stApp input {{
    color: var(--text-main) !important;
}}
[data-baseweb="popover"] ul, [role="listbox"], [role="option"] {{
    background: var(--bg-card) !important;
    color: var(--text-main) !important;
}}
.stApp .stButton button {{
    background: var(--bg-card);
    border: 1px solid var(--border-strong);
    color: var(--text-main);
    border-radius: 8px;
    min-height: 40px;
    font-weight: 600;
    transition: all 0.2s ease;
}}
.stApp .stButton button:hover {{
    border-color: var(--accent);
    color: var(--accent);
    transform: translateY(-1px);
}}
.stApp [data-testid="stFormSubmitButton"] button {{
    background: #2563eb !important;
    border-color: #2563eb !important;
    color: #ffffff !important;
    border-radius: 10px;
    min-height: 46px;
    font-weight: 700;
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.28);
    transition: all 0.2s ease;
}}
.stApp [data-testid="stFormSubmitButton"] button:hover {{
    background: #1d4ed8 !important;
    transform: translateY(-2px);
    box-shadow: 0 6px 18px rgba(37, 99, 235, 0.38);
}}
.stApp [data-testid="stFormSubmitButton"] button :is(p, span, svg) {{
    color: #ffffff !important;
}}

/* Tabs */
.stApp [role="tablist"] {{
    border-bottom: 1px solid var(--border);
    gap: 8px;
}}
.stApp [role="tab"][aria-selected="true"] p {{
    color: var(--accent) !important;
    font-weight: 700;
}}

/* Banner */
.banner {{
    width: 100%;
    border-radius: 16px;
    box-shadow: var(--shadow);
    margin-bottom: 18px;
}}

/* Stepper Cards */
.steps {{
    display: flex;
    gap: 14px;
    flex-wrap: wrap;
    margin: 8px 0 22px 0;
}}
.step {{
    flex: 1;
    min-width: 210px;
    padding: 16px 20px;
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-top: 3px solid var(--accent);
    border-radius: 12px;
    box-shadow: var(--shadow);
    font-size: 0.92rem;
    color: var(--text-muted);
    animation: rise 0.45s ease both;
}}
.step b {{
    display: block;
    color: var(--text-main);
    font-size: 1rem;
    margin-bottom: 4px;
}}

/* Metrics */
[data-testid="stMetric"] {{
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px 16px;
    box-shadow: var(--shadow);
    animation: rise 0.45s ease both;
}}
[data-testid="stMetricValue"] {{
    font-size: 1.55rem !important;
    font-weight: 700 !important;
}}

/* Verdict Banner */
.verdict {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 20px;
    flex-wrap: wrap;
    padding: 24px 28px;
    margin-top: 16px;
    border-radius: 16px;
    border: 1px solid;
    border-left-width: 8px;
    box-shadow: var(--shadow);
    animation: rise 0.5s ease both;
}}
.verdict.good {{
    background: var(--good-bg);
    border-color: var(--good-border);
    border-left-color: var(--good-accent);
}}
.verdict.bad {{
    background: var(--bad-bg);
    border-color: var(--bad-border);
    border-left-color: var(--bad-accent);
}}
.verdict-left {{
    flex: 1;
    min-width: 240px;
}}
.badge {{
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 800;
    letter-spacing: 0.8px;
    text-transform: uppercase;
    margin-bottom: 8px;
}}
.verdict.good .badge {{ background: var(--good-accent); color: #fff; }}
.verdict.bad .badge {{ background: var(--bad-accent); color: #fff; }}

.verdict h2 {{
    padding: 0 !important;
    margin: 0 !important;
    font-size: 1.65rem !important;
    font-weight: 800 !important;
}}
.verdict.good h2 {{ color: var(--good-title) !important; }}
.verdict.bad h2 {{ color: var(--bad-title) !important; }}
.verdict p {{
    margin: 6px 0 0 0 !important;
    font-size: 0.96rem;
}}
.verdict.good p {{ color: var(--good-text) !important; }}
.verdict.bad p {{ color: var(--bad-text) !important; }}

.score {{
    text-align: center;
    padding: 12px 20px;
    border-radius: 12px;
    background: var(--bg-card);
    border: 1px solid var(--border);
    min-width: 140px;
}}
.score b {{
    font-size: 2.5rem;
    display: block;
    line-height: 1.05;
    font-weight: 800;
}}
.verdict.good .score b {{ color: var(--good-title); }}
.verdict.bad .score b {{ color: var(--bad-title); }}
.score span {{
    font-size: 0.72rem;
    color: var(--text-muted);
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.4px;
}}

/* Gauge Meter */
.meter-wrap {{
    margin: 18px 0 24px 0;
    padding: 14px 18px;
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    box-shadow: var(--shadow);
}}
.meter {{
    position: relative;
    height: 12px;
    border-radius: 999px;
    background: var(--track);
    overflow: visible;
}}
.meter i {{
    display: block;
    height: 100%;
    border-radius: 999px;
    animation: grow 0.8s cubic-bezier(0.22, 1, 0.36, 1) both;
}}
.meter i.bad {{ background: linear-gradient(90deg, #f87171, #dc2626); }}
.meter i.good {{ background: linear-gradient(90deg, #34d399, #059669); }}
.meter u {{
    position: absolute;
    left: 50%;
    top: -4px;
    width: 2.5px;
    height: 20px;
    background: var(--marker);
    border-radius: 2px;
}}
.scale {{
    display: flex;
    justify-content: space-between;
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--text-muted);
    margin-top: 8px;
}}

/* SHAP Factor Cards */
.group {{
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: var(--shadow);
    min-height: 100%;
    animation: rise 0.5s ease both;
}}
.group.up {{ border-top: 4px solid var(--bar-up); }}
.group.down {{ border-top: 4px solid var(--bar-down); }}
.group h4 {{
    padding: 0 0 10px 0 !important;
    margin: 0 !important;
    font-size: 1rem !important;
    font-weight: 700 !important;
    border-bottom: 1px solid var(--border);
}}
.reason {{
    margin: 14px 0;
}}
.reason > div:first-child {{
    display: flex;
    justify-content: space-between;
    gap: 10px;
    font-size: 0.9rem;
}}
.reason span {{ color: var(--text-main); }}
.reason em {{
    font-style: normal;
    font-weight: 700;
    color: var(--text-main);
}}
.bar {{
    height: 8px;
    margin-top: 6px;
    border-radius: 999px;
    background: var(--track);
    overflow: hidden;
}}
.bar i {{
    display: block;
    height: 100%;
    border-radius: 999px;
    animation: grow 0.8s cubic-bezier(0.22, 1, 0.36, 1) both;
}}
.up .bar i {{ background: var(--bar-up); }}
.down .bar i {{ background: var(--bar-down); }}

/* Plot & About Containers */
.st-key-plot, .st-key-about, [data-testid="stExpander"] details {{
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 14px !important;
    padding: 20px !important;
    box-shadow: var(--shadow);
    animation: rise 0.5s ease both;
}}
.st-key-plot img {{ border-radius: 10px; }}

@keyframes rise {{ from {{ opacity: 0; transform: translateY(10px); }} to {{ opacity: 1; transform: none; }} }}
@keyframes grow {{ from {{ width: 0; }} }}
@keyframes shake {{ 25% {{ transform: translateX(-5px); }} 75% {{ transform: translateX(5px); }} }}
@media (prefers-reduced-motion: reduce) {{ * {{ animation: none !important; transition: none !important; }} }}
</style>""", unsafe_allow_html=True)

# --- Banner & Steps ---
uri = base64.b64encode(BANNER.encode()).decode()
st.markdown(
    f'<img class="banner" alt="Machine Failure Detection" src="data:image/svg+xml;base64,{uri}">',
    unsafe_allow_html=True
)

steps = [
    ("1. Enter sensor readings", "Use the side panel or load a healthy/failure preset."),
    ("2. Run prediction", "The Random Forest model evaluates the machine state."),
    ("3. Inspect explanation", "Review the risk score and top contributing SHAP factors.")
]
guide = st.empty()
guide.markdown(
    '<div class="steps">'
    + "".join(f'<div class="step"><b>{t}</b>{d}</div>' for t, d in steps)
    + '</div>',
    unsafe_allow_html=True
)

result_tab, global_tab, about_tab = st.tabs([
    ":material/speed: Prediction",
    ":material/bar_chart: What matters most",
    ":material/info: About the model"
])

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
            st.markdown(
                f"<style>{field} {{animation:shake .35s ease 2}} "
                f"{field} label p {{color:#ef4444 !important}} "
                f'{field} [data-testid="stTextInputRootElement"] {{border:2px solid #dc2626 !important;}} '
                f'{field}::after {{content:"{note}"; color:#ef4444; font-size:.78rem; font-weight:600}}</style>',
                unsafe_allow_html=True
            )

# --- Tab 1: Prediction ---
with result_tab:
    if "last" not in st.session_state:
        st.info("No prediction yet. Enter sensor values and press **Run Prediction** in the side panel.")
    else:
        row, errors = validate(st.session_state["last"])
        for message in errors:
            st.error(message)
        if not errors:
            try:
                with st.spinner("Analyzing sensor telemetry..."):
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
                badge = "Critical Alert" if is_bad else "Normal Operation"
                title = "Failure risk detected" if is_bad else "No failure flagged"
                advice = (
                    "Suggested next step: inspect this machine immediately before running it further."
                    if is_bad else
                    "This is not a guarantee: the model missed 27 of 71 failures in testing."
                )

                # Sensor Summary Row
                for column, name in zip(st.columns(5), LIMITS):
                    label, unit = name[:-1].split(" [")
                    column.metric(label, f"{row[name]:g} {unit}")

                # Verdict Card & Gauge
                st.markdown(
                    f'<div class="verdict {kind}">'
                    f'<div class="verdict-left">'
                    f'<span class="badge">{badge}</span>'
                    f'<h2>{"⚠" if is_bad else "✓"} {title}</h2>'
                    f'<p>{advice}</p>'
                    f'</div>'
                    f'<div class="score"><b>{score:.2f}</b><span>Risk Score (0–1)</span></div>'
                    f'</div>'
                    f'<div class="meter-wrap">'
                    f'<div class="meter"><i class="{kind}" style="width:{score * 100:.0f}%"></i><u></u></div>'
                    f'<div class="scale"><span>0.0 (Safe)</span><span>Threshold: 0.50</span><span>1.0 (Failure)</span></div>'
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
                    '<div class="group up"><h4>▲ Pushed failure risk up</h4>'
                    + reasons(effects[effects >= 0.001].head(4))
                    + '</div>',
                    unsafe_allow_html=True
                )
                right.markdown(
                    '<div class="group down"><h4>▼ Pushed failure risk down</h4>'
                    + reasons(effects[effects <= -0.001].head(4))
                    + '</div>',
                    unsafe_allow_html=True
                )
                st.caption(
                    "Longer bar indicates stronger influence on this prediction. "
                    "These reflect model behavior, not a proven physical root cause."
                )

                with st.expander("Technical details (SHAP values)"):
                    st.write(f"Baseline average score: **{base:.3f}** | This machine's score: **{score:.3f}**")
                    st.table(effects.rename("SHAP effect").map("{:.3f}".format))
            except Exception as e:
                st.error(f"Prediction failed for this input ({type(e).__name__}). Please check the values.")

# --- Tab 2: Global Importance ---
with global_tab:
    with st.container(border=True, key="plot"):
        st.subheader("What matters most to the model")
        st.caption("Global SHAP importance across the dataset, not just the current reading.")
        image = HERE.parent / "eval_xai/outputs/shap_global.png"
        if image.exists():
            st.columns([1, 6, 1])[1].image(str(image), use_container_width=True)
        else:
            st.info("Run evaluate_and_explain.py to generate the global plot.")

# --- Tab 3: About ---
with about_tab:
    with st.container(border=True, key="about"):
        st.subheader("Model evaluation metrics")
        for column, (label, value, meaning) in zip(st.columns(4), [
            ("Recall", "0.62", "Share of real failures caught"),
            ("Precision", "0.92", "Share of alarms that were right"),
            ("F1 Score", "0.74", "Balance of recall and precision"),
            ("ROC-AUC", "0.94", "How well it ranks risky machines")
        ]):
            column.metric(label, value)
            column.caption(meaning)
        st.markdown("---")
        st.write(
            "Random Forest classifier evaluated on **2,000 held-out rows** of the synthetic **AI4I 2020** dataset. "
            "Scores are raw model outputs and are not calibrated probabilities."
        )
