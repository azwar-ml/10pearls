# AgentWeather

[![Launch AgentWeather](https://img.shields.io/badge/Launch-AgentWeather-FF4B4B?logo=streamlit)](https://agent-weather-by-azwar.streamlit.app/)

[Open the hosted AgentWeather dashboard](https://agent-weather-by-azwar.streamlit.app/)

| Capability | Availability |
|---|---|
| Hosted dashboard | Public demonstration profile. Weather readings, forecasts and operational metrics are explicitly labeled examples. |
| Live provider data | Permissioned private review only. Hosted provider display requires account and product approval. |
| AgentWeather ML | Frozen experimental Lahore replay and explainability for private review. Operational forecasts, numerical ML AQI and UV remain unavailable. |

AgentWeather is a multi-city weather and air-quality intelligence project for the 10Pearls submission. It combines a Streamlit dashboard with city-scoped ingestion, retrospective model evaluation and an auditable LangGraph workflow. The public profile uses explicit demonstration fixtures. Current provider weather and operational forecasts require separate permissions and validation.

## Architecture

```mermaid
flowchart LR
    Demo[Demonstration fixtures] --> UI[Streamlit dashboard]
    Sources[Approved external sources] --> Ingest[City-scoped normalization and validation]
    Ingest -. Approved persistence .-> Store[Hopsworks Feature Store]
    Archive[Private historical reference] --> Models[Time-aware evaluation and frozen models]
    Models --> Graph[LangGraph]
    Graph --> Audit[Scoped metadata and monitoring]
    Audit -. Private review .-> UI
    Store -. Future operational binding .-> Graph
```

**Stack.** Python 3.11, Pandas, NumPy, SciPy, scikit-learn, Statsmodels, CPU PyTorch, LangGraph, Pydantic, HTTPX, SHAP, Hopsworks, Streamlit, Plotly, pytest, Ruff and GitHub Actions. Groq is optional and deterministic reporting works without it.

## Dashboard

| Page | What it shows |
|---|---|
| Weather Overview | City conditions, 24-hour outlook and data freshness |
| Air Quality | AQI scale, provider and pollutant context |
| Global Locations | City selection, comparison and operating state |
| AI Weather Report | Evidence-linked findings and wording provenance |
| Agent Observability | Recorded stages, outcomes and latency |
| Model Performance | Horizon-level metrics and baseline comparisons |
| Data Analytics | Historical series, date filters and data coverage |
| Explainable AI | Model contributions with their interpretation limits |
| Drift Monitoring | Reference-window comparisons and sample sufficiency |
| System Health | Pipeline outcomes, provider status and diagnostics |

The demo labels these displays as examples. Private review can show measured local telemetry and licensed retrospective evidence. Private screenshots and archives are excluded from publication.

## Data and model methodology

The ingest path resolves stable city IDs, normalizes timestamps and units, validates provenance, deduplicates events and checks source eligibility before storage. A provider forecast stays separate from an observation. Incompatible AQI scales remain separate. Offline Feature Store and cache contracts support city-scoped reads and persistent state only after permission checks.

The retrospective Lahore study compares seasonal and persistence baselines, SARIMAX, Random Forest and LSTM with chronological splits and exact +1h through +24h target alignment. Rain probability uses binary wet-hour labels derived from matched reference precipitation. Wind direction uses circular error with calm-wind exclusions. Retrospective TreeSHAP covers five scalar Random Forest outputs. Monitoring separates reference-window checks from operational drift. Production model promotion and numerical ML AQI and UV remain disabled.

LangGraph runs `supervisor → acquire → quality → forecast → verify → alert → drift → report` on the private live path. Replay skips acquisition and screening. Missing city or data paths report the unavailable state. Internal screening does not dispatch alerts.

## Run locally

From the repository root in PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
$env:AGENTWEATHER_DASHBOARD_MODE = "demo"
.venv\Scripts\python.exe scripts/run_dashboard.py --check
.venv\Scripts\python.exe scripts/run_dashboard.py --server.port=8501
```

Use `.venv/bin/python` on Linux. Set `AGENTWEATHER_DASHBOARD_MODE=live` for private local review. Live mode on this computer reads current OpenWeather and AQICN data when their keys are set, at most once per city every 30 minutes. Keep configuration overrides in an ignored local `.env` based on `.env.example`. The demo requires no credentials. Legitimate private acquisition, historical replay and optional model packages have separate permissions and configuration.

## Verification and deployment

CI installs hash-locked dependencies, runs Ruff and offline pytest, and validates configurations, versioned schemas and synthetic examples. External suites are opt-in. A manual CI run can prepare a source-only review candidate. The workflow has no deployment step.

```powershell
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe -m pytest -m "not live"
.venv\Scripts\python.exe scripts/smoke_check.py
```

See the [Community Cloud setup](docs/CLOUD_DEPLOYMENT.md) for the free, demo-only deployment. Current provider access, operational inference, public warning delivery, model promotion and schedule activation require separate validation and approval. The reference rain test had sparse wet events and does not establish operational rain skill. The repository does not grant a public open-source license.

## Author

© 2026 · Developed by [Azwar Waqar](https://azwarwaqar.me/)
