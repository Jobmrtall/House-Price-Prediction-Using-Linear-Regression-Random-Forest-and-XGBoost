"""Visual layer: real-estate listing theme (teal page, white sheet, yellow brand mark)."""

from __future__ import annotations

import html
from urllib.parse import quote

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------- design tokens
TEAL = "#2F6F66"
TEAL_LIGHT = "#E6F0EE"
INK = "#0E2A22"
TEXT = "#1F2A28"
MUTED = "#6B7671"
LINE = "#E7EAE8"
YELLOW = "#F6C431"
SERIES = [TEAL, YELLOW, INK, "#8FB8B0", "#C98B2E"]
SEQ_SCALE = [[0, "#DDEBE8"], [1, "#1F5A51"]]


def _uri(svg: str) -> str:
    return "url(\"data:image/svg+xml;utf8," + quote(svg) + "\")"


ICON = {
    "house": '<path d="M4 10.5 12 4l8 6.5V20H4z"/><path d="M9.5 20v-6h5v6"/>',
    "pin": '<path d="M12 21s-6.5-6.1-6.5-11A6.5 6.5 0 0 1 18.5 10c0 4.9-6.5 11-6.5 11z"/><circle cx="12" cy="10" r="2.3"/>',
}


def _icon_svg(name: str, color: str, width: float = 1.6) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" '
            f'stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round">{ICON[name]}</svg>')


# Original flat illustration of a modern single-storey house with a pool (no photo rights needed).
HERO_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 420" preserveAspectRatio="xMidYMid slice">
<defs>
<linearGradient id="sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#C9D3DC"/><stop offset="1" stop-color="#F1EEE8"/></linearGradient>
<linearGradient id="pool" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#9CCBF2"/><stop offset="1" stop-color="#3E8ED8"/></linearGradient>
<linearGradient id="glow" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#FFF3D9"/><stop offset="1" stop-color="#E9C994"/></linearGradient>
</defs>
<rect width="1200" height="420" fill="url(#sky)"/>
<g fill="#4D5B45" opacity=".85"><ellipse cx="80" cy="250" rx="90" ry="45"/><ellipse cx="210" cy="240" rx="80" ry="50"/><ellipse cx="1110" cy="248" rx="110" ry="42"/><ellipse cx="990" cy="245" rx="70" ry="38"/></g>
<rect y="262" width="1200" height="158" fill="#7D9460"/>
<g fill="#6B4A36"><rect x="0" y="232" width="330" height="40" opacity=".55"/><rect x="1010" y="232" width="190" height="40" opacity=".55"/></g>
<g stroke="#5A3D2C" stroke-width="3" opacity=".6">
<path d="M10 232v40M40 232v40M70 232v40M100 232v40M130 232v40M160 232v40M190 232v40M220 232v40M250 232v40M280 232v40M310 232v40M1030 232v40M1060 232v40M1090 232v40M1120 232v40M1150 232v40M1180 232v40"/></g>
<polygon points="150,300 1200,288 1200,330 120,342" fill="#4A4A4F"/>
<rect x="985" y="118" width="110" height="168" fill="#F4F4F1"/><rect x="1060" y="118" width="35" height="168" fill="#DCDCD7"/>
<rect x="640" y="104" width="350" height="186" fill="#CDBB95"/><rect x="640" y="104" width="350" height="18" fill="#BFAA80"/>
<rect x="688" y="150" width="120" height="140" fill="#2B2420"/><rect x="694" y="156" width="108" height="134" fill="url(#glow)"/>
<path d="M748 156v134" stroke="#2B2420" stroke-width="5"/>
<rect x="852" y="150" width="110" height="140" fill="#2B2420"/><rect x="858" y="156" width="98" height="134" fill="url(#glow)"/>
<path d="M907 156v134" stroke="#2B2420" stroke-width="5"/>
<g fill="#D9A33A" opacity=".55"><rect x="712" y="176" width="22" height="28"/><rect x="876" y="176" width="18" height="24"/><rect x="920" y="186" width="20" height="26"/></g>
<rect x="500" y="146" width="140" height="144" fill="#4D4842"/>
<g stroke="#5D5751" stroke-width="2"><path d="M500 166h140M500 186h140M500 206h140M500 226h140M500 246h140M500 266h140"/></g>
<rect x="380" y="146" width="120" height="144" fill="#2B2420"/><rect x="386" y="152" width="108" height="138" fill="#EDE3CC"/>
<path d="M440 152v138" stroke="#2B2420" stroke-width="4"/>
<rect x="352" y="136" width="300" height="12" fill="#3A3632"/>
<g fill="#E9E6DE"><rect x="620" y="268" width="90" height="22"/><rect x="1015" y="266" width="70" height="22"/></g>
<g fill="#5C7A3E"><rect x="626" y="258" width="78" height="12" rx="4"/><rect x="1021" y="256" width="58" height="12" rx="4"/></g>
<polygon points="240,330 1200,318 1200,392 200,404" fill="#F3F6F8"/>
<polygon points="262,334 1200,323 1200,386 226,396" fill="url(#pool)"/>
<g stroke="#FFFFFF" stroke-width="2" opacity=".45"><path d="M330 352c60-6 120 6 180 0s120 6 180 0 120 6 180 0 120 6 180 0"/><path d="M300 372c60-6 120 6 180 0s120 6 180 0 120 6 180 0 120 6 180 0"/></g>
<rect y="396" width="1200" height="24" fill="#CFCFCB"/>
<g fill="#F7F7F5"><path d="M150 300c10-12 40-12 56-6l-8 14h-48z"/><path d="M215 304c10-12 40-12 56-6l-8 14h-48z"/></g>
<path d="M118 226c40-26 120-26 160 0z" fill="#F2F2EF"/><path d="M198 226v80" stroke="#8C8C88" stroke-width="3"/>
</svg>"""

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Rubik:wght@300;400;500;600;700&display=swap');
html, body, .stApp, .stMarkdown, p, li, label, input, textarea, button, h1, h2, h3, h4, h5, h6,
[data-testid="stMetricValue"], [data-testid="stMetricLabel"], [data-testid="stCaptionContainer"] {{
  font-family: 'Rubik', system-ui, sans-serif !important;
}}
.stApp {{ background: linear-gradient(160deg, #47857B 0%, {TEAL} 55%, #285F57 100%); }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stToolbar"] {{ color: #fff; }}
.block-container {{
  max-width: 1200px; background: #fff; margin: 2.6rem auto 3rem; padding: 0 60px 3rem !important;
  border-radius: 4px; box-shadow: 0 24px 60px rgba(0,0,0,.22);
}}
h1, h2, h3 {{ color: {INK}; letter-spacing: -.01em; }}
p, li {{ color: {TEXT}; }}

/* header bar */
.st-key-topbar {{ margin: 0 -60px; padding: 30px 60px 26px; border-bottom: 1px solid {LINE}; width: calc(100% + 120px) !important; max-width: none !important; }}
.brand {{ display: flex; align-items: center; gap: 14px; }}
.brand-mark {{ width: 50px; height: 50px; background: {YELLOW}; display: flex; align-items: center; justify-content: center; }}
.brand-name {{ font-size: 1.05rem; line-height: 1.25; color: {INK}; }}
.brand-name b {{ font-weight: 500; }}
[data-testid="stPageLink"] a {{ background: transparent !important; justify-content: center; padding: 0; }}
[data-testid="stPageLink"] a p, [data-testid="stPageLink"] a span {{ color: {INK} !important; font-size: .95rem !important; }}
[data-testid="stPageLink"] a:hover p {{ color: {TEAL} !important; }}
.nav-active {{ text-align: center; font-size: .95rem; color: {INK}; font-weight: 500; padding: 2px 0 4px;
  border-bottom: 2px solid {YELLOW}; width: fit-content; margin: 0 auto; }}

/* sections inside the white sheet */
.hero-art {{ margin: 0 -60px; height: 380px; background-image: {_uri(HERO_SVG)}; background-size: cover; background-position: center; }}
.page-head {{ padding: 38px 0 8px; }}
.page-kicker {{ color: {MUTED}; font-size: .85rem; letter-spacing: .06em; text-transform: uppercase; }}
.page-title {{ font-size: 2.1rem; font-weight: 600; color: {INK}; margin: 6px 0 6px; }}
.page-sub {{ color: {MUTED}; max-width: 760px; line-height: 1.6; }}

.addr {{ display: flex; align-items: center; gap: 8px; color: {TEXT}; font-size: .9rem; margin-top: 8px; }}
.price {{ font-size: 2.35rem; font-weight: 700; color: {INK}; margin: 16px 0 6px; letter-spacing: -.01em; }}
.specs {{ color: {TEXT}; font-size: .92rem; }}
.specs b {{ font-weight: 600; }}
.specs .sep {{ display: inline-block; width: 1px; height: 12px; background: {LINE}; margin: 0 10px; vertical-align: middle; }}
.side-label {{ color: {TEXT}; font-size: .95rem; margin: 26px 0 10px; padding-top: 22px; border-top: 1px solid {LINE}; }}
.range-bar {{ position: relative; height: 8px; background: {TEAL_LIGHT}; margin: 18px 0 8px; }}
.range-fill {{ position: absolute; top: 0; bottom: 0; background: {TEAL}; }}
.range-dot {{ position: absolute; top: -5px; width: 18px; height: 18px; border-radius: 50%; background: {YELLOW}; border: 3px solid #fff; box-shadow: 0 0 0 1px {INK}; }}
.range-ends {{ display: flex; justify-content: space-between; color: {MUTED}; font-size: .82rem; }}
.small {{ color: {MUTED}; font-size: .84rem; line-height: 1.5; }}
.section-label {{ color: {TEXT}; font-size: 1rem; margin: 0 0 10px; font-weight: 500; }}
.about {{ color: {TEXT}; font-size: .93rem; line-height: 1.75; }}
.about b {{ font-weight: 500; }}
.rule {{ border-top: 1px solid {LINE}; margin: 26px 0 22px; }}
.grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 18px 24px; }}
.cell-l {{ color: {MUTED}; font-size: .76rem; margin-bottom: 4px; }}
.cell-v {{ color: {TEXT}; font-size: .92rem; }}

/* buttons: solid ink, square like the template */
.stButton button, .stDownloadButton button, .stFormSubmitButton button {{
  background: {INK}; color: #fff; border: 0; border-radius: 2px; font-weight: 500; padding: .6rem 1rem;
}}
.stButton button:hover, .stDownloadButton button:hover, .stFormSubmitButton button:hover {{ background: {TEAL}; color: #fff; }}
.stButton button p, .stDownloadButton button p, .stFormSubmitButton button p {{ color: #fff !important; }}

/* metrics */
[data-testid="stMetric"] {{ border-top: 1px solid {LINE}; padding: 14px 0 4px; }}
[data-testid="stMetricLabel"] p {{ color: {MUTED}; font-size: .82rem !important; }}
[data-testid="stMetricValue"] {{ color: {INK}; font-weight: 700; }}
[data-testid="stExpander"] details {{ border: 1px solid {LINE}; border-radius: 2px; }}
[data-testid="stDataFrame"] {{ border: 1px solid {LINE}; }}
[data-testid="stPlotlyChart"] {{ border: 1px solid {LINE}; }}
</style>
"""


def inject_css() -> None:
    icons = "".join(f".ico-{n} {{ background-image: {_uri(_icon_svg(n, INK))}; }}" for n in ICON)
    st.html(CSS + "<style>.ico { display:inline-block; flex:0 0 auto; background-repeat:no-repeat;"
                  " background-size:contain; }" + icons + "</style>")


def esc(text) -> str:
    return html.escape(str(text))


def ico(name: str, size: int = 16) -> str:
    return f'<span class="ico ico-{name}" style="width:{size}px;height:{size}px"></span>'


def topbar(pages: list, current: str) -> None:
    """Brand mark on the left, page links on the right (like the template's header)."""
    with st.container(key="topbar"):
        cols = st.columns([3.2] + [1] * len(pages), vertical_alignment="center")
        cols[0].html(f'<div class="brand"><div class="brand-mark">{ico("house", 30)}</div>'
                     f'<div class="brand-name"><b>Ames House Price</b><br>Predictor</div></div>')
        for col, page in zip(cols[1:], pages):
            if page.title == current:
                col.html(f'<div class="nav-active">{esc(page.title)}</div>')
            else:
                col.page_link(page, label=page.title)


def page_head(kicker: str, title: str, subtitle: str) -> None:
    st.html(f'<div class="page-head"><div class="page-kicker">{kicker}</div>'
            f'<div class="page-title">{title}</div><div class="page-sub">{subtitle}</div></div>')


def hero() -> None:
    st.html('<div class="hero-art" role="img" aria-label="Illustration of a modern house with a pool"></div>')


def detail_grid(items: list[tuple[str, str]]) -> str:
    cells = "".join(f'<div><div class="cell-l">{esc(k)}</div><div class="cell-v">{esc(v)}</div></div>'
                    for k, v in items)
    return f'<div class="grid">{cells}</div>'


def style_fig(fig: go.Figure, height: int | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_white", paper_bgcolor="#fff", plot_bgcolor="#fff",
        font=dict(family="Rubik, sans-serif", color=TEXT, size=13), title_font=dict(size=16, color=INK),
        margin=dict(l=20, r=20, t=56, b=20), **({"height": height} if height else {}),
    )
    fig.update_xaxes(gridcolor=LINE, zerolinecolor=LINE)
    fig.update_yaxes(gridcolor=LINE, zerolinecolor=LINE)
    return fig


px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = SERIES
