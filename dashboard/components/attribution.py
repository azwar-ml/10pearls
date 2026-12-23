"""Author attribution: the only place that defines its wording and link.

All markup here is constant, so nothing needs escaping. The portfolio address is the single
external author link that the page security tests allow.
"""

from __future__ import annotations

from dashboard.components.layout import html

AUTHOR = "Azwar Waqar"
PORTFOLIO_URL = "https://azwarwaqar.me/"
CREDIT = "© 2026 · Developed by "
PRODUCT = "AgentWeather · 10Pearls"
ATTRIBUTION_TEXT = CREDIT + AUTHOR
DISCLAIMER = "This credit does not imply endorsement or ownership by 10Pearls."

ABOUT_MARKDOWN = (
    "**AgentWeather**  \nCity-specific weather and air-quality intelligence.\n\n"
    f"{CREDIT}[{AUTHOR}]({PORTFOLIO_URL})\n\n{DISCLAIMER}"
)

_SIGNATURE = (
    f"<strong>{PRODUCT}</strong><br>{CREDIT}"
    f'<a class="aw-sign-name" href="{PORTFOLIO_URL}" target="_blank" rel="noopener noreferrer">'
    f'{AUTHOR}<span class="aw-sr"> (portfolio, opens in a new tab)</span></a></span>'
)


def sidebar_signature() -> None:
    """Render the sidebar footer."""
    html(f'<footer class="aw-sign" aria-label="Author attribution">{_SIGNATURE}</footer>')


def about_panel() -> None:
    """Application information with the full signature."""
    html(
        '<section class="aw-about" aria-label="About this application">'
        "<h2>About AgentWeather</h2>"
        "<p>City-specific weather and air-quality intelligence.</p>"
        f'<footer class="aw-sign">{_SIGNATURE}</footer>'
        f'<p class="aw-about-note">{DISCLAIMER}</p></section>'
    )
