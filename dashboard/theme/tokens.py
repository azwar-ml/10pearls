"""Design tokens for the AgentWeather dashboard.

Every colour, size and radius used by components, CSS and Plotly comes from here so
that the light and dark themes stay consistent. Values were checked for WCAG AA text
contrast against their respective surfaces.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ThemeName = Literal["dark", "light"]


@dataclass(frozen=True)
class Palette:
    name: ThemeName
    background: str
    surface: str
    elevated: str
    border: str
    border_strong: str
    text: str
    text_muted: str
    text_subtle: str
    accent: str
    accent_2: str
    accent_soft: str
    success: str
    warning: str
    critical: str
    info: str
    grid: str
    # Series colours: observed history, forecast, comparison series.
    observed: str
    forecast: str
    series: tuple[str, ...]


DARK = Palette(
    name="dark",
    background="#070C16",
    surface="#0D1524",
    elevated="#131D30",
    border="#1D2A3F",
    border_strong="#2B3B55",
    text="#EDF2F8",
    text_muted="#9DABBF",
    text_subtle="#8291A7",
    accent="#4CC2F1",
    accent_2="#A5A8F7",
    accent_soft="rgba(76,194,241,0.10)",
    success="#3DD68C",
    warning="#F5B544",
    critical="#FB7D7D",
    info="#4CC2F1",
    grid="rgba(157,171,191,0.10)",
    observed="#C9D3E1",
    forecast="#4CC2F1",
    series=("#4CC2F1", "#A5A8F7", "#3DD6C1", "#F5B544", "#F489C0", "#A3E05F"),
)

LIGHT = Palette(
    name="light",
    background="#F3F5F9",
    surface="#FFFFFF",
    elevated="#EEF2F7",
    border="#E0E6EE",
    border_strong="#C8D1DD",
    text="#0B1324",
    text_muted="#475467",
    text_subtle="#5A6779",
    accent="#0B6BA8",
    accent_2="#5847D1",
    accent_soft="rgba(11,107,168,0.07)",
    success="#0B7A4B",
    warning="#A85A06",
    critical="#B42318",
    info="#0B6BA8",
    grid="rgba(11,19,36,0.07)",
    observed="#334155",
    forecast="#0B6BA8",
    series=("#0B6BA8", "#5847D1", "#0F766E", "#A85A06", "#BE185D", "#4D7C0F"),
)

PALETTES: dict[ThemeName, Palette] = {"dark": DARK, "light": LIGHT}

FONT_SANS = (
    "Inter, 'Segoe UI Variable', 'Segoe UI', system-ui, -apple-system, Roboto, "
    "'Helvetica Neue', Arial, sans-serif"
)
FONT_MONO = "'JetBrains Mono', 'Cascadia Mono', Consolas, 'SFMono-Regular', Menlo, monospace"

# Type scale in rem (base 16 px). Deliberately restrained: one display size for the hero
# reading, a compact page title, and section titles only slightly larger than body text.
TYPE = {
    "display": "3rem",
    "h1": "1.375rem",
    "h2": "1rem",
    "h3": "0.875rem",
    "body": "0.875rem",
    "small": "0.8125rem",
    "micro": "0.6875rem",
}

SPACE = {"xs": "4px", "sm": "8px", "md": "12px", "lg": "16px", "xl": "24px", "xxl": "32px"}
RADIUS = {"sm": "6px", "md": "10px", "lg": "14px", "pill": "999px"}

CHART_HEIGHT = {"spark": 44, "compact": 240, "default": 320, "tall": 420}

# Semantic status tones used by badges and status dots.
Tone = Literal["neutral", "accent", "success", "warning", "critical", "info", "demo"]


def palette(theme: ThemeName) -> Palette:
    return PALETTES.get(theme, DARK)


def tone_color(p: Palette, tone: Tone) -> str:
    return {
        "neutral": p.text_muted,
        "accent": p.accent,
        "success": p.success,
        "warning": p.warning,
        "critical": p.critical,
        "info": p.info,
        "demo": p.accent_2,
    }[tone]
