"""Global city selection and search.

* The selected ``city_id`` lives in ``st.session_state`` (shared by every page) and is
  mirrored to the ``?city=`` query parameter for deep links.
* Search runs only on explicit form submission (no per-keystroke calls), is bounded
  in length, rate-limited per session, and memoized. Search is read-only: choosing a
  result never registers, activates or trains a city.
"""

from __future__ import annotations

import time

import streamlit as st

from dashboard.services.contracts import CitySearchResult, CitySummary
from dashboard.services.data_service import MAX_QUERY_LENGTH, DashboardDataService
from dashboard.utils.formatting import md

CITY_KEY = "aw_city_id"
SIDEBAR_KEY = "aw_sidebar_city"
RECENT_KEY = "aw_recent_cities"
SEARCH_KEY = "aw_search_result"
LAST_SEARCH_KEY = "aw_last_search_at"
SEARCH_COOLDOWN_S = 1.5
MAX_RECENT = 6
SEARCH_MEMO_KEY = "aw_search_memo"
SEARCH_TTL_S = 300
MAX_MEMO = 16


def _cached_search(
    service: DashboardDataService, query: str, country: str | None, now: float
) -> CitySearchResult:
    owner, saved = st.session_state.get(SEARCH_MEMO_KEY, (None, {}))
    memo = (
        {key: entry for key, entry in saved.items() if now < entry[0]}
        if owner == id(service)
        else {}
    )
    key = (query.casefold(), country)
    existing = memo.get(key)
    if existing is None:
        result = service.search_cities(query, country)
        memo[key] = (now + SEARCH_TTL_S, result)
        if len(memo) > MAX_MEMO:
            del memo[next(iter(memo))]
    else:
        result = existing[1]
    st.session_state[SEARCH_MEMO_KEY] = (id(service), memo)
    return result


def city_label(city: CitySummary) -> str:
    region = f", {city.region}" if city.region else ""
    return f"{city.name}{region}, {city.country_name}"


def get_city(service: DashboardDataService) -> CitySummary | None:
    """Resolve the selected city, initialising from query param or the first registry city."""
    city_id = st.session_state.get(CITY_KEY)
    if city_id is None:
        qp = st.query_params.get("city")
        if isinstance(qp, str) and 0 < len(qp) <= 64:
            city_id = qp
    city = _metadata(service, city_id) if city_id else None
    if city is None:
        cities = service.list_cities()
        city = cities[0] if cities else None
    if city is not None and (
        st.session_state.get(CITY_KEY) != city.city_id
        or city.city_id not in st.session_state.get(RECENT_KEY, [])
    ):
        set_city(city.city_id)
    return city


def _metadata(service: DashboardDataService, city_id: str) -> CitySummary | None:
    try:
        return service.get_city_metadata(city_id)
    except Exception:  # A malformed id from a URL must not crash the page.
        return None


def set_city(city_id: str) -> None:
    st.session_state[CITY_KEY] = city_id
    recent: list[str] = st.session_state.setdefault(RECENT_KEY, [])
    if city_id in recent:
        recent.remove(city_id)
    recent.insert(0, city_id)
    del recent[MAX_RECENT:]
    try:
        st.query_params["city"] = city_id
    except Exception:  # pragma: no cover - query params unavailable in some contexts
        pass


def recent_cities(service: DashboardDataService) -> list[CitySummary]:
    out = []
    for cid in st.session_state.get(RECENT_KEY, []):
        city = _metadata(service, cid)
        if city:
            out.append(city)
    return out


def sidebar_selector(service: DashboardDataService, current: CitySummary | None) -> None:
    """Sidebar selectbox over registered cities plus the current (possibly searched) city."""
    cities = service.list_cities()
    options = {c.city_id: c for c in cities}
    if current is not None and current.city_id not in options:
        options = {current.city_id: current, **options}
    if not options:
        st.caption("No registered cities available.")
        return
    ids = list(options)
    # The widget state must follow the selected city, which may have been changed by
    # search, Recently viewed or Global Locations. Sync it before the widget exists;
    # user picks are applied through on_change, so a stale widget value never wins.
    if current is not None:
        st.session_state[SIDEBAR_KEY] = current.city_id
    elif st.session_state.get(SIDEBAR_KEY) not in options:
        st.session_state[SIDEBAR_KEY] = ids[0]
    st.selectbox(
        "Current city",
        ids,
        format_func=lambda cid: city_label(options[cid]),
        key=SIDEBAR_KEY,
        on_change=_on_sidebar_change,
        help="Registered cities. Use Search to explore other cities (read-only).",
    )


def _on_sidebar_change() -> None:
    set_city(st.session_state[SIDEBAR_KEY])


def run_search(
    service: DashboardDataService, query: str, country: str | None
) -> CitySearchResult | None:
    """Bounded, rate-limited, memoized search. Returns None when throttled."""
    query = " ".join(query.split())[:MAX_QUERY_LENGTH]
    country = (country or "").strip().upper()[:2] or None
    now = time.monotonic()
    last = st.session_state.get(LAST_SEARCH_KEY, 0.0)
    if now - last < SEARCH_COOLDOWN_S:
        return None
    st.session_state[LAST_SEARCH_KEY] = now
    result = _cached_search(service, query, country, now)
    st.session_state[SEARCH_KEY] = result
    return result


def search_form(service: DashboardDataService, *, key: str = "aw_search") -> None:
    """Explicit-submit search form with country disambiguation and selection."""
    with st.form(key, clear_on_submit=False, border=False):
        c1, c2 = st.columns([3, 1])
        query = c1.text_input(
            "City name", max_chars=MAX_QUERY_LENGTH, placeholder="e.g. London", key=f"{key}_q"
        )
        country = c2.text_input(
            "Country",
            max_chars=2,
            placeholder="ISO-2",
            help="Optional ISO 3166 alpha-2 code, e.g. GB or CA.",
            key=f"{key}_c",
        )
        submitted = st.form_submit_button("Search", icon=":material/search:", width="stretch")
    if submitted:
        code = country.strip()
        if not query.strip():
            st.session_state.pop(SEARCH_KEY, None)
            st.warning("Enter a city name to search.")
        elif code and (len(code) != 2 or not code.isascii() or not code.isalpha()):
            st.session_state.pop(SEARCH_KEY, None)
            st.warning("Enter a two-letter country code, such as GB.")
        elif run_search(service, query, country) is None:
            st.info("Please wait a moment before searching again.")
    result: CitySearchResult | None = st.session_state.get(SEARCH_KEY)
    if result is None:
        return
    if not result.candidates:
        st.caption(md(result.message or f"No cities found for “{result.query}”."))
        return
    labels = {
        c.city_id: md(city_label(c))
        + (
            ("  ·  registered" if service.mode == "demo" else "  ·  in catalog")
            if c.city_id in result.registered_ids
            else ""
        )
        for c in result.candidates
    }
    st.caption(f"{len(result.candidates)} result(s) for “{md(result.query)}”. Search is read-only.")
    pick = st.radio(
        "Matches",
        list(labels),
        format_func=labels.get,
        key=f"{key}_pick",
        label_visibility="collapsed",
    )
    chosen = next(c for c in result.candidates if c.city_id == pick)
    st.caption(f"{chosen.latitude:.4f}, {chosen.longitude:.4f} · {md(chosen.timezone)}")
    if st.button(
        "Open city",
        key=f"{key}_open",
        icon=":material/arrow_forward:",
        type="primary",
        width="stretch",
    ):
        if service.mode == "live" and _metadata(service, chosen.city_id) is None:
            st.warning("This search result is no longer available. Search for the city again.")
            return
        set_city(chosen.city_id)
        st.rerun()
