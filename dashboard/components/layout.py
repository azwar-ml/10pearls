"""Application shell helpers: theme detection, style injection, headers and sections."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import streamlit as st

from dashboard.services.data_service import DashboardDataService, create_service
from dashboard.theme.tokens import FONT_MONO, FONT_SANS, Palette, Tone, palette, tone_color
from dashboard.utils.formatting import esc

ASSETS = Path(__file__).resolve().parents[1] / "assets"


@st.cache_resource(show_spinner=False)
def get_service() -> DashboardDataService:
    """One read-only service per process. Pages never construct their own."""
    return create_service()


def current_palette() -> Palette:
    """Active palette from Streamlit's theme switcher (Settings → Theme)."""
    theme_type = None
    try:
        theme_type = getattr(st.context.theme, "type", None)
    except Exception:  # pragma: no cover - context unavailable outside a session
        theme_type = None
    return palette("light" if theme_type == "light" else "dark")


STYLES = ASSETS / "styles"
PAGE_STYLES = STYLES / "pages"


@lru_cache(maxsize=32)
def _read_css(path: str, mtime_ns: int) -> str:  # mtime in the key: edits apply on rerun
    return Path(path).read_text(encoding="utf-8")


def _css_file(path: Path) -> str:
    """Stylesheet text, safe to place inside a <style> element.

    Streamlit's HTML sanitizer drops a whole <style> element whose text looks like markup
    (e.g. "<page>" in a comment), so "<" is replaced by its CSS escape.
    """
    try:
        css = _read_css(str(path), path.stat().st_mtime_ns)
    except OSError:
        return ""
    return css.replace("<", "\\3c ")


def _stylesheet() -> str:
    return _css_file(STYLES / "app.css")


def inject_page_css(module: str) -> None:
    """Page-owned rules from assets/styles/pages/<module>.css, if the file exists."""
    if not module.replace("_", "").isalnum():
        return
    css = _css_file(PAGE_STYLES / f"{module}.css")
    if css:
        st.html(f"<style>{css}</style>")


def _css_vars(p: Palette) -> str:
    pairs = {
        "background": p.background,
        "surface": p.surface,
        "elevated": p.elevated,
        "border": p.border,
        "border-strong": p.border_strong,
        "text": p.text,
        "text-muted": p.text_muted,
        "text-subtle": p.text_subtle,
        "accent": p.accent,
        "accent-2": p.accent_2,
        "accent-soft": p.accent_soft,
        "success": p.success,
        "warning": p.warning,
        "critical": p.critical,
        "font-mono": FONT_MONO,
        # Relief of the engraved author signature: shade of the cut and light on its lip.
        "engrave-cut": "rgba(0,0,0,0.6)" if p.name == "dark" else "rgba(16,32,56,0.14)",
        "engrave-lip": "rgba(255,255,255,0.07)" if p.name == "dark" else "#FFFFFF",
    }
    body = "".join(f"--aw-{k}:{v};" for k, v in pairs.items())
    # Body font comes from .streamlit/config.toml. Never override [class*='st-'] here: it
    # would replace the Material Symbols font on Streamlit's own icons.
    return f":root{{{body}--aw-font-sans:{FONT_SANS};}}"


def inject_styles(p: Palette) -> None:
    st.html(f"<style>{_css_vars(p)}\n{_stylesheet()}</style>")


# Streamlit's shell has no main or page-navigation landmark, and its icon fonts expose ligature
# names ("partly_cloudy_day") to screen readers. This constant script only sets ARIA attributes.
_A11Y_SCRIPT = """<script>(() => {
  if (window.__awA11y) return;
  const set = (el, k, v) => { if (el && el.getAttribute(k) !== v) el.setAttribute(k, v); };
  const apply = () => {
    set(document.querySelector('[data-testid="stMain"]'), 'role', 'main');
    const nav = document.querySelector('[data-testid="stSidebarNav"]');
    set(nav, 'role', 'navigation');
    set(nav, 'aria-label', 'Dashboard pages');
    const icons = '[data-testid="stIconMaterial"], [data-testid="stExpanderIcon"]';
    document.querySelectorAll(icons).forEach((el) => {
      const host = el.closest('a, button, summary');
      if (host && host.textContent.trim() !== el.textContent.trim()) set(el, 'aria-hidden', 'true');
    });
  };
  let queued = false;
  window.__awA11y = new MutationObserver(() => {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => { queued = false; apply(); });
  });
  window.__awA11y.observe(document.body, { childList: true, subtree: true });
  apply();
})();</script>"""


def inject_accessibility() -> None:
    st.html(_A11Y_SCRIPT, unsafe_allow_javascript=True)


def icon(name: str, *, size: int | None = None, color: str | None = None) -> str:
    """Material Symbols Rounded glyph markup (font bundled with Streamlit)."""
    style = []
    if size:
        style.append(f"font-size:{size}px")
    if color:
        style.append(f"color:{color}")
    style_attr = f' style="{";".join(style)}"' if style else ""
    return f'<span class="aw-icon" aria-hidden="true"{style_attr}>{esc(name)}</span>'


def html(markup: str) -> None:
    """Render trusted component markup. All dynamic values must already be escaped."""
    st.markdown(markup, unsafe_allow_html=True)


def page_header(
    title: str,
    subtitle: str | None = None,
    *,
    eyebrow: str | None = None,
    icon_name: str | None = None,
) -> None:
    eb = ""
    if eyebrow:
        glyph = icon(icon_name, size=14) if icon_name else ""
        eb = f'<div class="aw-eyebrow">{glyph}{esc(eyebrow)}</div>'
    sub = f'<div class="aw-subtitle">{esc(subtitle)}</div>' if subtitle else ""
    html(
        f'<div class="aw-pagehead"><div>{eb}<h1 class="aw-title">{esc(title)}</h1>{sub}</div></div>'
    )


def section(title: str, caption: str | None = None) -> None:
    cap = f'<span class="aw-cap">{esc(caption)}</span>' if caption else ""
    html(f'<div class="aw-section"><h2>{esc(title)}</h2>{cap}</div>')


def tone_style(p: Palette, tone: Tone) -> str:
    return f"--aw-tone:{tone_color(p, tone)}"


def mode_banner(service: DashboardDataService) -> None:
    """Global, always-visible data-mode label. Demo data is never presented as current."""
    if service.mode == "demo":
        html(
            '<div class="aw-demo" role="note" aria-label="Data mode">'
            f"{icon('science', size=16)}<strong>DEMONSTRATION MODE</strong>"
            "<span>Deterministic sample data from a fixed snapshot. Not real or current "
            "weather, model, agent or monitoring output.</span></div>"
        )
    elif service.mode == "unavailable":
        html(
            '<div class="aw-demo aw-live-off" role="note">'
            f"{icon('cloud_off', size=16)}<strong>LIVE MODE · BACKEND NOT CONNECTED</strong>"
            "<span>No synthetic fallback is used. Views show their availability status."
            "</span></div>"
        )


def kv_list(rows: list[tuple[str, str]]) -> str:
    """Key/value grid markup. Values must already be escaped/sanitized."""
    body = "".join(f'<div class="k">{esc(k)}</div><div class="v">{v}</div>' for k, v in rows)
    return f'<div class="aw-kv">{body}</div>'
