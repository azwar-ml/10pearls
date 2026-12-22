"""AgentWeather dashboard entry point.

Run from the repository root:
    .venv\\Scripts\\python.exe -m streamlit run dashboard/app.py

Data mode is selected with AGENTWEATHER_DASHBOARD_MODE=demo|live (default: live).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT, ROOT / "src"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import streamlit as st  # noqa: E402

from dashboard.components.attribution import (  # noqa: E402
    ABOUT_MARKDOWN,
    sidebar_signature,
)
from dashboard.components.city_selector import (  # noqa: E402
    recent_cities,
    set_city,
    sidebar_selector,
)
from dashboard.components.layout import (  # noqa: E402
    ASSETS,
    html,
    icon,
    inject_accessibility,
    inject_page_css,
    inject_styles,
    mode_banner,
    tone_style,
)
from dashboard.components.navigation import (  # noqa: E402
    build_pages,
    render_header,
    spec_for,
    view_context,
)
from dashboard.components.status_panel import LIFECYCLE_META, MODE_META  # noqa: E402
from dashboard.services.contracts import DASHBOARD_CONTRACT_VERSION  # noqa: E402
from dashboard.utils.formatting import esc, md  # noqa: E402
from dashboard.utils.timezones import fmt_local, utc_offset_label  # noqa: E402

st.set_page_config(
    page_title="AgentWeather",
    page_icon=str(ASSETS / "mark.svg"),
    layout="wide",
    initial_sidebar_state="auto",
    menu_items={"About": ABOUT_MARKDOWN},
)

ctx = view_context()
p = ctx.palette
inject_styles(p)
inject_accessibility()
st.logo(str(ASSETS / f"logo_{p.name}.svg"), icon_image=str(ASSETS / "mark.svg"), size="large")

nav = st.navigation(build_pages(), position="sidebar", expanded=True)

with st.sidebar:
    sidebar_selector(ctx.service, ctx.city)
    if ctx.city is not None:
        c = ctx.city
        life_label, life_tone, _ = LIFECYCLE_META[c.lifecycle]
        mode_label_city, _, mode_icon = MODE_META[c.mode]
        html(
            '<div class="aw-side-city" aria-label="Selected city status">'
            f'<div class="r"><span>{icon("schedule", size=14)} '
            f"{esc(fmt_local(ctx.now, c.timezone, '%H:%M'))} "
            f"{esc(utc_offset_label(ctx.now, c.timezone))}</span>"
            f"<span>{icon(mode_icon, size=14)} {esc(mode_label_city)}</span></div>"
            f'<div class="r"><span><span class="aw-dot" style="{tone_style(p, life_tone)}">'
            f"</span> {esc(life_label)}</span></div></div>"
        )
    recent = [
        c for c in recent_cities(ctx.service) if ctx.city is None or c.city_id != ctx.city.city_id
    ]
    if recent:
        with st.expander("Recently viewed", icon=":material/history:"):
            for c in recent[:5]:
                if st.button(
                    md(f"{c.name}, {c.country_code}"), key=f"aw_recent_{c.city_id}", width="stretch"
                ):
                    set_city(c.city_id)
                    st.rerun()
    st.divider()
    mode_label, mode_tone = {
        "demo": ("Demonstration data", "demo"),
        "live": ("Live backend", "success"),
        "unavailable": ("Live · backend not connected", "warning"),
    }[ctx.service.mode]
    html(
        f'<div class="aw-side-foot"><span class="aw-chip" style="{tone_style(p, mode_tone)}">'
        f"{icon('science' if ctx.service.mode == 'demo' else 'cloud', size=13)}"
        f"Data mode: {esc(mode_label)}</span><br>"
        f"Dashboard contract v{DASHBOARD_CONTRACT_VERSION}<br>"
        "Theme: ⋮ menu → Settings → Theme</div>"
    )
    sidebar_signature()

spec = spec_for(nav.title)
if spec is not None:
    inject_page_css(spec.module)
mode_banner(ctx.service)
render_header(nav.title, spec.icon if spec else None, ctx, group=spec.group if spec else None)
nav.run()
