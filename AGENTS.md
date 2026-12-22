# Repository instructions

## Project and boundaries

AgentWeather forecasts eight weather and AQI values at every hourly horizon from +1h to +24h for each onboarded city. Read README, the PRD, and the relevant architecture and test documents before changing behavior. Inspect existing code and callers, reuse real implementations, preserve backward compatibility unless a change is requested, and keep interfaces versioned.

- Keep business logic in `src/agentweather`, dashboard code in `dashboard`, policies in `configs`, scheduling in `.github/workflows`, and offline and integration checks in `tests`.
- Keep source adapters, normalization and features, storage, model training and evaluation, four primary agents, and UI separate. Inject external clients at entry points. Keep imports free of network, credentials validation, and disk writes.
- Use Python 3.11 through the Windows launcher for environment creation and `.venv\Scripts\python.exe` thereafter. Use typed boundaries, UTC-aware timestamps, Ruff-compatible formatting, and focused tests. CI uses Ubuntu and Python 3.11.

## Data and security

- Key all operational records and models by immutable `city_id`. Filter by city before joins, reads, evaluations, and inference. Render local times with IANA zones and preserve offsets through DST folds.
- Train with features available at or before the origin. Join labels by exact UTC timestamp, enforce target maturity and purge split boundaries. Fit preprocessing on training data only.
- Record source classifications, availability times, units, and AQI scale. Keep incompatible scales separate. Verify provider terms and historical access before storing or sharing real data. Mark unavailable values explicitly.
- Bound concurrency, attempts, timeouts, and quota use. Honor Retry-After, maintain durable city watermarks, and use idempotent keys. Schedule active cities within the configured limit.
- Keep secrets, restricted data, and model binaries out of Git. Redact source URLs, provider payloads and credentials from logs. Keep production secrets off pull-request workflows. Require credentials when the corresponding live operation is invoked. Keep Groq optional with deterministic fallback behavior.

## Delivery and review

- Version artifacts with the city, output, schema and feature signature, dataset identity, and immutable artifact version. Promote only on comparable validation evidence and preserve prior versions for rollback.
- Run relevant focused checks and the offline pytest, Ruff, import and dependency checks for foundation changes. Use mocked or expressly authorized integration tests.
- Keep PRD traceability, data contracts, diagrams, runbooks, and reported limitations current. Document actual outcomes and unsupported cases.
- Keep Git changes scoped. Check status and diff before handing off. Respect approval requirements for commits, pushes, licensing, production workflows and deployments. Avoid global Git configuration and force pushes.
