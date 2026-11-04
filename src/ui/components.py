"""Reusable UI building blocks. app.py composes these; it holds no raw HTML."""

from __future__ import annotations

from contextlib import contextmanager
from html import escape
from typing import Iterator

import streamlit as st

import config


def hero() -> None:
    chips = "".join(f'<span class="qv-chip">{escape(b)}</span>' for b in config.ENGINE_BADGES)
    st.html(
        f"""
        <section class="qv-hero" aria-label="{escape(config.APP_NAME)}">
          <h1 class="qv-wordmark">{escape(config.APP_NAME)}</h1>
          <p class="qv-tagline">{escape(config.APP_TAGLINE)}</p>
          <div class="qv-chips">{chips}</div>
        </section>
        """
    )


@contextmanager
def card(key: str, title: str | None = None, icon: str | None = None) -> Iterator[None]:
    """Bordered, elevated surface. ``key`` must be unique on the page."""
    with st.container(border=True, key=f"qv_card_{key}"):
        if title:
            st.subheader(title, icon=f":material/{icon}:" if icon else None)
        yield


def metric_card(label: str, value: str, help: str | None = None) -> None:
    st.metric(label, value, help=help, border=True)


def model_badge(model_name: str) -> None:
    st.badge(f"Produced by: {model_name}", icon=":material/memory:", color="violet")


def warning_banner(title: str, body: str) -> None:
    st.warning(body, title=title, icon=":material/warning:")


def unreliable_banner(reason: str) -> None:
    st.error(reason, title="Not reliable", icon=":material/report:")


def error_card(title: str, message: str, next_step: str) -> None:
    st.error(f"{message}\n\n**What to do next:** {next_step}", title=title, icon=":material/error:")


def empty_state(key: str, icon: str, title: str, body: str) -> None:
    with st.container(border=True, key=f"qv_empty_{key}", horizontal_alignment="center"):
        st.markdown(f"## :material/{icon}:", text_alignment="center")
        st.markdown(f"**{title}**", text_alignment="center")
        st.caption(body, text_alignment="center")


def human_bytes(n: int) -> str:
    size = float(n)
    for unit in ("B", "KB", "MB"):
        if size < 1024 or unit == "MB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} MB"
