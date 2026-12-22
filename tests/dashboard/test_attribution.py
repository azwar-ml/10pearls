"""The author credit keeps its exact wording and link everywhere it appears."""

from __future__ import annotations

import html as html_lib
import re
from pathlib import Path

import pytest
from conftest import goto, raw_markup

from dashboard.components.attribution import ABOUT_MARKDOWN, ATTRIBUTION_TEXT, PORTFOLIO_URL

ROOT = Path(__file__).resolve().parents[2]
EXPECTED = "© 2026 AgentWeather for 10Pearls by Azwar waqar"
LINK = re.compile(r'<a [^>]*href="https://azwarwaqar\.me/"[^>]*>Azwar waqar<')


def _visible(markup: str) -> str:
    without_hint = re.sub(r'<span class="aw-sr">.*?</span>', "", markup)
    return html_lib.unescape(re.sub(r"<[^>]+>", "", without_hint))


def test_wording_and_link_are_exact():
    assert ATTRIBUTION_TEXT == EXPECTED
    assert PORTFOLIO_URL == "https://azwarwaqar.me/"


@pytest.mark.parametrize("mode", ["demo", "live"])
def test_credit_is_in_the_sidebar_and_about_section(make_app, mode):
    at = goto(make_app(mode, None), "system_health")
    assert not at.exception
    side = "\n".join(m.value for m in at.sidebar.markdown)
    assert EXPECTED in _visible(side) and LINK.search(side)
    main = "\n".join(m.value for m in at.main.markdown)
    assert "About AgentWeather" in main and EXPECTED in _visible(main) and LINK.search(main)
    assert "does not imply endorsement" in main


def test_links_open_safely_and_say_so(make_app):
    tags = re.findall(r"<a [^>]*azwarwaqar[^>]*>", raw_markup(make_app("demo", None)))
    assert tags and all('rel="noopener noreferrer"' in tag for tag in tags)
    assert "opens in a new tab" in raw_markup(make_app("demo", None))


def test_about_menu_and_readme_carry_the_same_credit():
    link = "© 2026 AgentWeather for 10Pearls by [Azwar waqar](https://azwarwaqar.me/)"
    assert link in ABOUT_MARKDOWN
    assert link in (ROOT / "README.md").read_text(encoding="utf-8")
