"""Fungsi bantu tampilan yang dipakai semua halaman."""
import streamlit as st


def inject_css():
    st.markdown(
        """
        <style>
        h1 { font-weight: 800 !important; letter-spacing: -0.5px; }
        .subtitle { color: #6B7A90; font-size: 1.1rem; margin: -0.6rem 0 1.4rem 0; }
        .step-num { color: #2563EB; font-weight: 700; font-size: 0.95rem; }
        .big-name { font-size: 1.55rem; font-weight: 700; line-height: 1.25; }
        div[data-testid="stMetricValue"] { font-size: 2.1rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def header(title: str, subtitle: str = ""):
    st.title(title)
    if subtitle:
        st.markdown(f'<p class="subtitle">{subtitle}</p>', unsafe_allow_html=True)


def include_grades() -> bool:
    return bool(st.session_state.get("inc_g", True))


def scenario_label(inc: bool) -> str:
    return "dengan G1 dan G2" if inc else "tanpa G1 dan G2"


def pct(x: float) -> str:
    return f"{x * 100:.1f}%".replace(".", ",")


def num(x: float, d: int = 3) -> str:
    return f"{x:.{d}f}".replace(".", ",")
