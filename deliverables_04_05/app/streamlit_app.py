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

# --- Session State & Theme Callback ---
st.session_state.setdefault("dark", False)

def toggle_theme():
    st.session_state["dark"] = not st.session_state["dark"]

dark = st.session_state["dark"]

# Sync Streamlit internal base theme so inputs, menus & popovers follow cleanly
target_base = "dark" if dark else "light"
if st.get_option("theme.base") != target_base:
    st._config.set_option("theme.base", target_base)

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

# --- Theme Palette ---
if dark:
    bg = "#0e0e0d"
    bg_elevated = "#161614"
    bg_input = "#121210"
    grid = "rgba(255, 255, 255, 0.04)"
    border = "#282724"
    border_strong = "#3d3b36"
    text = "#f2f0ea"
    text_muted = "#9c9990"
    accent = "#d95d39"
    accent_hover = "#e56a46"
    good = "#34d399"
    good_bg = "rgba(16, 185, 129, 0.11)"
    good_border = "rgba(52, 211, 153, 0.35)"
    bad = "#f87171"
    bad_bg = "rgba(239, 68, 68, 0.12)"
    bad_border = "rgba(248, 113, 113, 0.38)"
    bar_up = "#d95d39"
    bar_down = "#6b8e78"
    track = "#252420"
    cursor_dot = "#f2f0ea"
    cursor_ring = "rgba(217, 93, 57, 0.6)"
    stat_shadow = "0 8px 28px rgba(255, 255, 255, 0.06), 0 0 0 1px rgba(255, 255, 255, 0.08)"
    stat_shadow_hover = "0 12px 34px rgba(255, 255, 255, 0.10), 0 0 0 1px rgba(217, 93, 57, 0.45)"
else:
    bg = "#f4f2ec"
    bg_elevated = "#fbfaf7"
    bg_input = "#ffffff"
    grid = "rgba(17, 17, 16, 0.045)"
    border = "#dedbd2"
    border_strong = "#c7c3b7"
    text = "#141413"
    text_muted = "#66635b"
    accent = "#c84b28"
    accent_hover = "#b23e1e"
    good = "#1f6f50"
    good_bg = "#eef7f3"
    good_border = "#b7dccb"
    bad = "#b42318"
    bad_bg = "#fdf1ef"
    bad_border = "#f2c0ba"
    bar_up = "#c84b28"
    bar_down = "#2d5a4c"
    track = "#e5e2d8"
    cursor_dot = "#141413"
    cursor_ring = "rgba(200, 75, 40, 0.45)"
    stat_shadow = "0 8px 24px rgba(20, 20, 19, 0.06), 0 0 0 1px rgba(222, 219, 210, 0.9)"
    stat_shadow_hover = "0 12px 30px rgba(20, 20, 19, 0.10), 0 0 0 1px rgba(200, 75, 40, 0.4)"

# --- CSS ---
st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

html {{ scroll-behavior: smooth; }}

/* Hide default sidebar & footer */
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {{
    display: none !important;
}}
#MainMenu, footer {{ visibility: hidden; }}
[data-testid="stHeader"] {{
    background: transparent !important;
    height: 0.4rem !important;
}}

/* Force Theme Background & Text on Root */
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
    background-color: {bg} !important;
    color: {text} !important;
    font-family: 'Inter', -apple-system, sans-serif !important;
}}

.stApp {{
    background-image:
        linear-gradient(to right, {grid} 1px, transparent 1px),
        linear-gradient(to bottom, {grid} 1px, transparent 1px) !important;
    background-size: 48px 48px !important;
    transition: background-color 0.3s ease, color 0.3s ease;
}}

.block-container {{
    max-width: 1180px;
    padding-top: 1.4rem;
    padding-bottom: 4.5rem;
}}

/* Global Text Color Fix */
.stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp p, .stApp label, .stApp li, .stApp summary,
.stApp th, .stApp td {{
    color: {text} !important;
}}
.stApp [data-testid="stCaptionContainer"] p {{
    color: {text_muted} !important;
}}

/* Navbar */
.brand {{
    font-family: 'Inter', sans-serif;
    font-weight: 800;
    font-size: 0.98rem;
    letter-spacing: 0.14em;
    color: {text};
}}
.brand .dot {{ color: {accent}; }}

.nav-pill {{
    display: inline-flex;
    align-items: center;
    gap: 18px;
    padding: 8px 22px;
    border-radius: 999px;
    background: {bg_elevated};
    border: 1px solid {border};
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    letter-spacing: 0.06em;
    box-shadow: 0 2px 12px rgba(0, 0, 0, 0.04);
}}
.nav-pill a {{
    color: {text_muted} !important;
    text-decoration: none !important;
    font-weight: 500;
    transition: color 0.2s ease;
}}
.nav-pill a:hover {{ color: {text} !important; }}
.nav-pill .sep {{ color: {border_strong}; }}
.live-dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: {good};
    display: inline-block;
}}
.live-txt {{
    color: {text_muted};
    font-size: 0.7rem;
}}

/* Circular Moon / Sun Toggle */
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
    background: {bg_elevated} !important;
    border: 1px solid {border_strong} !important;
    color: {text} !important;
    font-size: 1.15rem !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    transition: transform 0.3s ease, border-color 0.25s ease !important;
}}
.st-key-theme_btn button:hover {{
    border-color: {accent} !important;
    color: {accent} !important;
    transform: rotate(20deg) scale(1.06) !important;
}}

/* Home Hero Section (No top line, tighter website spacing) */
.hero {{
    padding: 46px 0 42px 0;
    margin: 10px 0 48px 0;
}}
.hero-top {{
    display: flex;
    justify-content: space-between;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.73rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: {text_muted};
    margin-bottom: 28px;
}}
.hero-grid {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 40px;
    flex-wrap: wrap;
}}
.hero h1 {{
    font-family: 'Inter', sans-serif !important;
    font-size: 4.1rem !important;
    font-weight: 700 !important;
    line-height: 0.98 !important;
    letter-spacing: -0.035em !important;
    margin: 0 !important;
    padding: 0 !important;
    color: {text} !important;
}}
.hero h1 em {{
    font-family: 'Instrument Serif', Georgia, serif;
    font-style: italic;
    font-weight: 400;
    color: {accent};
}}
.hero-right {{
    max-width: 420px;
}}
.hero-sub {{
    font-size: 1.02rem;
    line-height: 1.62;
    color: {text_muted} !important;
    margin: 0 0 24px 0;
}}
.hero-actions {{
    display: flex;
    align-items: center;
    gap: 14px;
    flex-wrap: wrap;
}}
.cta-primary {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 13px 26px;
    border-radius: 999px;
    background: {accent};
    color: #ffffff !important;
    text-decoration: none !important;
    font-size: 0.9rem;
    font-weight: 600;
    transition: transform 0.2s ease, background-color 0.2s ease;
}}
.cta-primary:hover {{
    background: {accent_hover};
    transform: translateY(-2px);
}}
.cta-ghost {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 12px 22px;
    border-radius: 999px;
    border: 1px solid {border_strong};
    background: {bg_elevated};
    color: {text} !important;
    text-decoration: none !important;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    transition: border-color 0.2s ease;
}}
.cta-ghost:hover {{
    border-color: {accent};
    color: {accent} !important;
}}

/* Highlight Boxes for Hero Stats */
.hero-stats {{
    display: grid;
    grid-template-columns: repeat(4, minmax(150px, 1fr));
    gap: 18px;
    margin-top: 44px;
}}
@media (max-width: 768px) {{
    .hero-stats {{
        grid-template-columns: repeat(2, 1fr);
    }}
}}
.stat-item {{
    background: {bg_elevated};
    border-radius: 16px;
    padding: 20px 22px;
    box-shadow: {stat_shadow};
    transition: transform 0.25s ease, box-shadow 0.25s ease;
}}
.stat-item:hover {{
    transform: translateY(-3px);
    box-shadow: {stat_shadow_hover};
}}
.stat-item b {{
    display: block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.55rem;
    font-weight: 600;
    color: {text};
    margin-bottom: 4px;
}}
.stat-item span {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: {text_muted};
}}

/* Section Headers */
.section-kicker {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: {accent};
    margin: 12px 0 6px 0;
}}
.section-title {{
    font-family: 'Inter', sans-serif;
    font-size: 1.9rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: {text};
    margin: 0 0 18px 0;
}}

/* Form Card & Inputs */
[data-testid="stForm"] {{
    background: {bg_elevated} !important;
    border: 1px solid {border} !important;
    border-radius: 16px !important;
    padding: 26px 28px !important;
    margin-bottom: 28px !important;
    box-shadow: {stat_shadow};
}}
.stApp [data-testid="stTextInputRootElement"],
.stApp [data-baseweb="input"],
.stApp [data-baseweb="base-input"],
.stApp [data-baseweb="select"] > div {{
    background-color: {bg_input} !important;
    color: {text} !important;
    border: 1px solid {border_strong} !important;
    border-radius: 10px !important;
}}
.stApp input {{
    color: {text} !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.92rem !important;
}}
[data-baseweb="popover"] ul, [role="listbox"], [role="option"] {{
    background: {bg_elevated} !important;
    color: {text} !important;
}}

/* Buttons */
.stApp .stButton button {{
    background: {bg_elevated} !important;
    border: 1px solid {border_strong} !important;
    color: {text} !important;
    border-radius: 999px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.78rem !important;
    min-height: 38px !important;
    transition: all 0.2s ease !important;
}}
.stApp .stButton button:hover {{
    border-color: {accent} !important;
    color: {accent} !important;
}}
.stApp [data-testid="stFormSubmitButton"] button {{
    background: {accent} !important;
    border: 1px solid {accent} !important;
    color: #ffffff !important;
    border-radius: 999px !important;
    min-height: 46px !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
}}
.stApp [data-testid="stFormSubmitButton"] button:hover {{
    background: {accent_hover} !important;
    transform: translateY(-1px);
}}
.stApp [data-testid="stFormSubmitButton"] button p,
.stApp [data-testid="stFormSubmitButton"] button span {{
    color: #ffffff !important;
}}

/* Tabs */
.stApp [role="tablist"] {{
    border-bottom: 1px solid {border};
    gap: 18px;
    margin-bottom: 20px;
}}
.stApp [role="tab"] p {{
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.78rem !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: {text_muted} !important;
}}
.stApp [role="tab"][aria-selected="true"] p {{
    color: {text} !important;
    font-weight: 700 !important;
}}
.stApp [role="tab"][aria-selected="true"] {{
    border-bottom-color: {accent} !important;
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
.verdict.good {{ background: {good_bg}; border-color: {good_border}; }}
.verdict.bad {{ background: {bad_bg}; border-color: {bad_border}; }}
.verdict-kicker {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-bottom: 6px;
}}
.verdict.good .verdict-kicker {{ color: {good}; }}
.verdict.bad .verdict-kicker {{ color: {bad}; }}
.verdict h2 {{
    font-family: 'Instrument Serif', Georgia, serif !important;
    font-size: 2.3rem !important;
    font-weight: 400 !important;
    line-height: 1.05 !important;
    margin: 0 !important;
    padding: 0 !important;
}}
.verdict.good h2 {{ color: {good} !important; }}
.verdict.bad h2 {{ color: {bad} !important; }}
.verdict p {{
    margin: 8px 0 0 0 !important;
    font-size: 0.94rem;
    color: {text_muted} !important;
}}
.score-box {{ text-align: right; min-width: 140px; }}
.score-box b {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 2.9rem;
    font-weight: 600;
    line-height: 1;
    display: block;
}}
.verdict.good .score-box b {{ color: {good}; }}
.verdict.bad .score-box b {{ color: {bad}; }}
.score-box span {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: {text_muted};
}}

/* Meter */
.meter-wrap {{ margin: 14px 0 26px 0; }}
.meter {{
    position: relative;
    height: 10px;
    border-radius: 999px;
    background: {track};
}}
.meter i {{
    display: block;
    height: 100%;
    border-radius: 999px;
    animation: grow 0.8s cubic-bezier(0.22, 1, 0.36, 1) both;
}}
.meter i.bad {{ background: {bad}; }}
.meter i.good {{ background: {good}; }}
.meter u {{
    position: absolute;
    left: 50%;
    top: -5px;
    width: 2px;
    height: 20px;
    background: {text};
}}
.scale {{
    display: flex;
    justify-content: space-between;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: {text_muted};
    margin-top: 8px;
}}

/* SHAP Cards */
.group {{
    background: {bg_elevated};
    border: 1px solid {border};
    border-radius: 14px;
    padding: 20px 22px;
    height: 100%;
    box-shadow: {stat_shadow};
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
    border-bottom: 1px solid {border};
}}
.group.up h4 {{ color: {bar_up} !important; }}
.group.down h4 {{ color: {bar_down} !important; }}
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
    background: {track};
    overflow: hidden;
}}
.bar i {{
    display: block;
    height: 100%;
    border-radius: 999px;
    animation: grow 0.75s cubic-bezier(0.22, 1, 0.36, 1) both;
}}
.up .bar i {{ background: {bar_up}; }}
.down .bar i {{ background: {bar_down}; }}

/* Metrics & Containers */
[data-testid="stMetric"] {{
    background: {bg_elevated} !important;
    border: 1px solid {border} !important;
    border-radius: 12px !important;
    padding: 14px 16px !important;
    box-shadow: {stat_shadow};
}}
[data-testid="stMetricLabel"] p {{
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.72rem !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: {text_muted} !important;
}}
[data-testid="stMetricValue"] {{
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 1.5rem !important;
    font-weight: 600 !important;
}}
.st-key-plot, .st-key-about, [data-testid="stExpander"] details {{
    background: {bg_elevated} !important;
    border: 1px solid {border} !important;
    border-radius: 16px !important;
    padding: 22px !important;
    box-shadow: {stat_shadow};
}}
.st-key-plot img {{ border-radius: 10px; }}

/* Custom Smooth Cursor */
@media (pointer: fine) {{
    #neuron-dot {{
        position: fixed;
        top: 0; left: 0;
        width: 7px; height: 7px;
        border-radius: 50%;
        background: {cursor_dot};
        pointer-events: none;
        z-index: 999999;
        transform: translate(-50%, -50%);
        transition: opacity 0.2s ease, background-color 0.3s ease;
    }}
    #neuron-ring {{
        position: fixed;
        top: 0; left: 0;
        width: 34px; height: 34px;
        border-radius: 50%;
        border: 1.5px solid {cursor_ring};
        pointer-events: none;
        z-index: 999998;
        transform: translate(-50%, -50%);
        transition: width 0.22s ease, height 0.22s ease, border-color 0.22s ease, opacity 0.2s ease;
    }}
    #neuron-ring.hovering {{
        width: 52px;
        height: 52px;
        border-color: {accent};
    }}
}}

@keyframes rise {{ from {{ opacity: 0; transform: translateY(10px); }} to {{ opacity: 1; transform: none; }} }}
@keyframes grow {{ from {{ width: 0; }} }}
</style>""", unsafe_allow_html=True)

# --- Top Navbar ---
nav_l, nav_m, nav_r = st.columns([2.8, 6.2, 1.0], vertical_alignment="center")
with nav_l:
    st.markdown(
        '<div class="brand">MACHINE FAILURE<span class="dot">.</span></div>',
        unsafe_allow_html=True
    )
with nav_m:
    st.markdown(
        '<div class="nav-pill">'
        '<a href="#home">Home</a>'
        '<a href="#diagnose">Diagnose</a>'
        '<a href="#results">Insights</a>'
        '<span class="sep">|</span>'
        '<span class="live-dot"></span><span class="live-txt">MODEL LIVE</span>'
        '</div>',
        unsafe_allow_html=True
    )
with nav_r:
    icon_label = "☀" if dark else "☾"
    st.button(
        icon_label,
        key="theme_btn",
        help="Toggle light / dark mode",
        on_click=toggle_theme
    )

# --- Smooth Trailing Cursor Script ---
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

# --- 1. Dedicated Home Page / Hero Section ---
st.markdown(
    '<section id="home" class="hero">'
    '<div class="hero-top">'
    '<span>(PREDICTIVE MAINTENANCE PLATFORM)</span>'
    '<span>AI4I 2020 · RANDOM FOREST · SHAP</span>'
    '</div>'
    '<div class="hero-grid">'
    '<div>'
    '<h1>Machine Failure,<br><em>made visible.</em></h1>'
    '</div>'
    '<div class="hero-right">'
    '<p class="hero-sub">An interactive diagnostic system for industrial machinery. '
    'Feed in live sensor readings to detect failure risk before breakdown and understand exactly which physical factors drove the model’s decision.</p>'
    '<div class="hero-actions">'
    '<a class="cta-primary" href="#diagnose">Explore &amp; Predict ↓</a>'
    '<a class="cta-ghost" href="#results">View insights</a>'
    '</div>'
    '</div>'
    '</div>'
    '<div class="hero-stats">'
    '<div class="stat-item"><b>0.94</b><span>ROC-AUC Score</span></div>'
    '<div class="stat-item"><b>0.92</b><span>Precision</span></div>'
    '<div class="stat-item"><b>2,000</b><span>Test Samples</span></div>'
    '<div class="stat-item"><b>6</b><span>Sensor Features</span></div>'
    '</div>'
    '</section>',
    unsafe_allow_html=True
)

# --- 2. Input Section ---
st.markdown('<div id="diagnose" class="section-kicker">01 / DIAGNOSTIC CONSOLE</div>', unsafe_allow_html=True)
st.markdown('<div class="section-title">Enter sensor readings</div>', unsafe_allow_html=True)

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

# --- 3. Results & Insights Section ---
st.markdown('<div id="results" style="height:24px;"></div>', unsafe_allow_html=True)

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
                        return f'<p style="color:{text_muted}; margin-top:12px;">No notable factor.</p>'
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


/* 1. Fix Home Page to fill exactly one full viewport down to the stats boxes */
.hero {
    min-height: calc(100vh - 115px);
    display: flex;
    flex-direction: column;
    justify-content: center;
    padding: 24px 0 36px 0;
    margin: 0 0 60px 0;
}

/* 2. Complete Fix for Type Selectbox in Dark & Light Mode */
.stApp [data-testid="stSelectbox"] div,
.stApp [data-baseweb="select"] > div,
.stApp [data-baseweb="select"] div[role="button"],
.stApp [data-baseweb="select"] input {
    background-color: {bg_input} !important;
    color: {text} !important;
    border-color: {border_strong} !important;
    border-radius: 10px !important;
}
.stApp [data-baseweb="select"] span,
.stApp [data-baseweb="select"] div[value] {
    color: {text} !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.92rem !important;
}
.stApp [data-baseweb="select"] svg {
    fill: {text} !important;
    color: {text} !important;
}
[data-baseweb="popover"],
[data-baseweb="popover"] ul,
[role="listbox"],
[role="option"] {
    background-color: {bg_elevated} !important;
    color: {text} !important;
}
[role="option"]:hover,
[role="option"][aria-selected="true"] {
    background-color: {accent} !important;
    color: #ffffff !important;
}


