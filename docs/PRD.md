# Product requirements

## Problem and users

Weather and AQI conditions vary by city and hour. Residents need a readable 24-hour outlook, sensitive groups need locally relevant AQI and UV guidance, and outdoor workers need timing for heat, rain and wind. Operators need traceable forecasts, bounded provider usage and repeatable recovery.

| ID | User story and functional requirement | Acceptance |
|---|---|---|
| F01 | As a resident, I can disambiguate and select a city worldwide. | Show country, region, coordinates and IANA zone. Persist a stable city ID and an activation state. Limit active cities and schedule active cities only. |
| F02 | As an operator, I can onboard, backfill and deactivate a city. | Check source coverage and permissions, validate data, run shared transforms and initial training, and expose insufficient data. |
| F03 | As an operator, I can ingest OpenWeather and AQICN hourly with optional Open-Meteo archives. | Retain source kind, arrival time, units and AQI scale. Normalize, align, deduplicate and flag missing values. Recover missed windows with bounded retries and idempotent writes. |
| F04 | As a resident, I can see all forecast horizons from +1h to +24h. | Target UTC time equals origin plus horizon. Cover AQI, temperature, precipitation, rain probability, humidity, UV, wind speed and direction. Mark missing city or output coverage. |
| F05 | As an ML operator, I can train and compare city models. | Use seasonal naive, SARIMAX, Random Forest and LSTM. Use chronological splits, walk-forward validation, exact labels, causal temporal and atmospheric features, and city-fitted preprocessing. |
| F06 | As an ML operator, I can promote and roll back champions. | Select by city/output with comparable validation, baseline improvement and appropriate losses. Keep evaluation, model versions and previous champions. |
| F07 | As a resident or worker, I receive severity-based alerts and a weather report. | Configure rules for six categories and three audiences. Deduplicate alerts, report daily and after new/escalated alerts, and ground all facts in validated values. |
| F08 | As an operator, I can audit four agents and retrain on drift. | One LangGraph with Forecast, Alert, Weather Report and Drift nodes; durable ledger, agent decisions and failure status; mature-forecast joins and guarded retraining. |
| F09 | As a dashboard user, I can inspect forecasts, reports and operational history. | Display city-local times and DST offsets, missing data, agent activity, analytics, performance, explanations, drift and logs. |
| F10 | As an ML reviewer, I can inspect model behavior. | Store scoped explanations tied to model versions, data, features and run, and document unsupported explanation methods. |

## Quality and constraints

City activation and operating mode are separate. Managed cities are eligible for scheduled hourly ingestion, daily training, and drift-triggered retraining. On-demand cities remain idle until an explicit request and reuse existing history and compatible models. Search is read-only. Promotion to managed requires an explicit operator action.

If a city has no compatible model, show initialization status and identify any provider forecast by source. A request never triggers model training. Expired forecasts and hazard alerts must never appear as current. Cache refreshes must respect provider permissions and request quotas.

Search must bound query length, response size, concurrent provider requests and retry count. A deployed shared search surface must also enforce per-client and account-wide budgets. Synthetic fixture IDs must be excluded from production dataset retrieval, inference, and dashboard analytics. Multi-process cache coordination requires a shared admission or refresh owner.

| ID | Requirement | Acceptance |
|---|---|---|
| N01 | City isolation and time integrity | City appears in all operational keys and all joins use UTC; the UI uses IANA zones. Reject cross-city observations and model loads. |
| N02 | Reliable jobs and provider limits | Respect storage and API budgets, separate retries from permanent failures, record provenance, versioned schemas and resumable state, and test idempotency. |
| N03 | Security and permissions | Blank credential templates, no secrets or restricted datasets in Git/logs, explicit live credential checks, and no production credentials on untrusted PRs. |
| N04 | Optional LLM | Groq free-tier configuration and provider-independent interface. Disabled, missing, limited or invalid generation uses deterministic wording. |
| N05 | Maintainable implementation | Python 3.11 monorepo, typed interfaces, local offline tests, dependency profiles, GitHub CI and scheduled jobs gated on readiness. |
| N06 | Deployment constraints | Ephemeral jobs, Hopsworks Feature Store/Model Registry, Streamlit, and no custom always-on API or infrastructure service. |

Submission deliverables include source, configs, workflows, test results, architecture and traceability documents, and, in later phases, validated models, explainability evidence, operational dashboards and a final report. Phase 00 covers the local foundation and repository preparation. See [Roadmap](ROADMAP.md).
