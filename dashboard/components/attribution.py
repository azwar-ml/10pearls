"""Author attribution: the only place that defines its wording and link.

All markup here is constant, so nothing needs escaping. The portfolio address is the single
external author link that the page security tests allow.
"""

from __future__ import annotations

from dashboard.components.layout import html

AUTHOR = "Azwar waqar"
PORTFOLIO_URL = "https://azwarwaqar.me/"
CREDIT = "© 2026 AgentWeather for 10Pearls by "
ATTRIBUTION_TEXT = CREDIT + AUTHOR
DISCLAIMER = "This credit does not imply endorsement or ownership by 10Pearls."

ABOUT_MARKDOWN = (
    "**AgentWeather**  \nCity-specific weather and air-quality intelligence.\n\n"
    f"{CREDIT}[{AUTHOR}]({PORTFOLIO_URL})\n\n{DISCLAIMER}"
)

_SIGNATURE = (
    f'<span class="aw-sign-text">{CREDIT}'
    f'<a class="aw-sign-name" href="{PORTFOLIO_URL}" target="_blank" rel="noopener noreferrer">'
    f'{AUTHOR}<span class="aw-sr"> (portfolio, opens in a new tab)</span></a></span>'
)


def sidebar_signature() -> None:
    """Small engraved plate at the end of the sidebar."""
    html(f'<div class="aw-sign" role="note" aria-label="Author attribution">{_SIGNATURE}</div>')


def about_panel() -> None:
    """Application information with the full signature."""
    html(
        '<section class="aw-about" aria-label="About this application">'
        "<h2>About AgentWeather</h2>"
        "<p>City-specific weather and air-quality intelligence.</p>"
        f'<div class="aw-sign aw-sign-lg">{_SIGNATURE}</div>'
        f'<p class="aw-about-note">{DISCLAIMER}</p></section>'
    )
