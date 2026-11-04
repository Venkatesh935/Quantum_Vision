"""Design-system CSS, injected once per run from app.py.

Base colours, fonts and radii come from .streamlit/config.toml. This file only
adds what the theme cannot express: the gradient hero, card elevation and hover
states. Selectors target our own classes (``qv-*``) and Streamlit's ``st-key-*``
classes, which Streamlit generates from the ``key=`` we pass. No private
Streamlit class names are used.
"""

from __future__ import annotations

import streamlit as st

PALETTE = {
    "bg": "#0B1220",
    "surface": "#121A2B",
    "border": "#1F2A40",
    "brand": "#7C5CFF",  # decorative only; fails AA under white text
    "primary": "#6D4AFF",  # interactive surfaces (white text 5.15:1)
    "violet_text": "#9B85FF",  # violet text on bg (6.41:1)
    "cyan": "#22D3EE",
    "success": "#34D399",
    "warning": "#FBBF24",
    "error": "#F87171",
    "text": "#E5E7EB",
    "muted": "#94A3B8",
}

_CSS = """
<style>
:root {{
  --qv-bg: {bg};
  --qv-surface: {surface};
  --qv-border: {border};
  --qv-brand: {brand};
  --qv-primary: {primary};
  --qv-violet-text: {violet_text};
  --qv-cyan: {cyan};
  --qv-text: {text};
  --qv-muted: {muted};
  --qv-shadow: 0 1px 2px rgba(0, 0, 0, .35), 0 8px 24px rgba(0, 0, 0, .25);
  --qv-mono: 'JetBrains Mono', ui-monospace, 'Cascadia Code', Consolas, monospace;
}}

/* ---------- hero ---------- */
.qv-hero {{
  padding: 24px 24px 20px;
  border: 1px solid var(--qv-border);
  border-radius: 16px;
  background:
    radial-gradient(120% 140% at 0% 0%, rgba(124, 92, 255, .18) 0%, transparent 55%),
    radial-gradient(120% 140% at 100% 0%, rgba(34, 211, 238, .10) 0%, transparent 50%),
    var(--qv-surface);
  box-shadow: var(--qv-shadow);
}}
.qv-wordmark {{
  margin: 0;
  font-size: 2rem;
  line-height: 1.15;
  font-weight: 800;
  letter-spacing: -0.02em;
  background: linear-gradient(90deg, #A996FF 0%, var(--qv-brand) 45%, var(--qv-cyan) 100%);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}}
.qv-tagline {{
  margin: 8px 0 16px;
  max-width: 62ch;
  color: var(--qv-muted);
  font-size: .95rem;
  line-height: 1.5;
}}
.qv-chips {{ display: flex; flex-wrap: wrap; gap: 8px; }}
.qv-chip {{
  padding: 4px 10px;
  border: 1px solid var(--qv-border);
  border-radius: 999px;
  background: rgba(11, 18, 32, .6);
  color: var(--qv-text);
  font: 500 .78rem/1.4 var(--qv-mono);
}}
.qv-chip::before {{ content: "●"; margin-right: 6px; color: var(--qv-cyan); }}

/* ---------- cards: any container created with key="qv_card_*" ---------- */
[class*="st-key-qv_card_"] {{
  box-shadow: var(--qv-shadow);
  transition: border-color .15s ease, box-shadow .15s ease;
}}
[class*="st-key-qv_card_"]:hover {{
  border-color: rgba(124, 92, 255, .45);
}}

/* ---------- empty states: key="qv_empty_*" ---------- */
[class*="st-key-qv_empty_"] {{
  padding: 32px 16px;
  border-style: dashed;
}}

/* ---------- primary action: key="qv_primary_*" ---------- */
[class*="st-key-qv_primary_"] button:not(:disabled) {{
  border: 0;
  background: linear-gradient(90deg, var(--qv-primary), #5B3DF5);
  color: #fff;
  transition: filter .15s ease, transform .15s ease;
}}
[class*="st-key-qv_primary_"] button:not(:disabled):hover {{
  filter: brightness(1.12);
  transform: translateY(-1px);
}}

/* numbers in metadata read better in mono */
[class*="st-key-qv_card_"] [data-testid="stMetricValue"] {{ font-family: var(--qv-mono); }}

@media (max-width: 640px) {{
  .qv-hero {{ padding: 16px; }}
  .qv-wordmark {{ font-size: 1.6rem; }}
}}
</style>
"""


def inject_css() -> None:
    st.html(_CSS.format(**PALETTE))
