# AgentWeather final technical report

AgentWeather is an end-to-end AI-powered weather intelligence platform developed by **Azwar Waqar** for 10Pearls. It connects city-aware acquisition, data quality, deterministic features, retrospective model evaluation, LangGraph reporting, monitoring and a ten-page dashboard. The public dashboard is an explicitly labeled demonstration. Operator-only review has verified real provider acquisition and frozen model replay in separate routes.

[Public dashboard](https://agent-weather-by-azwar.streamlit.app/) · [GitHub repository](https://github.com/azwar-ml/10pearls) · [Assignment requirements](PRD.md) · [Deployment instructions](CLOUD_DEPLOYMENT.md)

## 1. Architecture and workflows

```mermaid
flowchart LR
    Sources[Approved source adapters] --> Ingest[Normalize and validate city hours]
    Ingest --> Features[Point-in-time features and matured labels]
    Features --> Eval[Retrospective training and evaluation]
    Eval --> Frozen[Versioned frozen model inventory]
    Frozen --> Replay[Private experimental replay]
    Ingest -. Approved offline tables .-> Store[Hopsworks]
    Sources --> Review[Private source review]
    Review --> Graph[LangGraph rules and reporting]
    Replay --> Graph
    Graph --> Monitor[Scoped metadata and monitoring]
    Demo[Labeled fixtures] --> UI[Streamlit dashboard]
    Monitor -. Approved local read .-> UI
```

Configured cities use stable IDs and IANA timezones. Managed and on-demand operating modes are distinct. Lahore is the managed candidate and London the on-demand candidate. Both remained initialized as inactive in the verified registry migration. Search does not enroll cities or trigger training. Live acquisition, historical backfill, feature generation, scored replay, monitoring and presentation are separate modules. Provider refresh, archive replay and production promotion do not share a control path.

## 2. Sources, ingestion and features

| Source | Implemented use and observed evidence |
|---|---|
| OpenWeather | Private Lahore checks validated current weather, native provider forecasts and pollution. Provider-model estimates retain their classification. The 1–5 air-quality scale never substitutes for US EPA or a reported AQICN index. |
| AQICN | Adapter validates station distance, age, scale and provenance. Previous probes found eligible results in four other cities. The final private Lahore probe returned unavailable. The dashboard snapshot cache excludes AQICN. [AQICN terms](https://aqicn.org/api/tos/) |
| Open-Meteo ERA5 | Approved local historical reference. Lahore has a full 2025 hourly window and London has one bounded coverage day. The archive is reanalysis. It does not establish station-grounded history or public display rights for the project. [Source terms](https://open-meteo.com/en/terms) |

HTTP transport bounds attempts and timeouts, handles transient failures and redacts credential-bearing requests. Ingestion normalizes units, preserves source and availability timestamps, aligns to a UTC hourly grid, deduplicates, and validates before an allowlisted persistence operation. Offline tests verify chunk resume, timestamp alignment and idempotence. AQI fusion never averages incompatible scales.

The feature pipeline provides lags at 1, 3, 6, 12, 24, 48 and 168 hours, rolling statistics over 3, 6, 12, 24 and 72 hours, cyclical local-time encodings, pollutant features, temperature–humidity interaction, rates and wind sine/cosine. Missingness, age and fallback indicators keep sparse data visible. Forward fill is bounded and only uses prior eligible readings. A supplied seasonal median profile must be fitted on the earlier training partition. Precipitation is never imputed as zero. An imputed feature cannot become a target. Targets join exact UTC instants and require mature reference data.

The final private snapshot integration refreshes on demand when the 30-minute cache TTL or an earlier observation expiry is reached, with a five-minute retry floor. Individual expired values are still filtered. Localhost alone does not enable it. The operator must confirm permissions and set `PRIVATE_OPENWEATHER_SNAPSHOT_APPROVED=true` with a valid key.

## 3. Historical reference and EDA

Lahore’s permitted ERA5 archive supplied 8,760 hours and 61,320 normalized local measurements. London’s 24-hour check established sampled coverage only. The Lahore replay reused 27 checkpoints and made zero repeat HTTP requests. The archive contains seven native fields and no approved numerical AQI or UV labels.

The analysis includes coverage, distributions, seasonal patterns, rolling statistics, outliers, ACF/PACF, stationarity, correlations and a wind rose. Lahore’s ERA5 temperature ranged from 5.1°C to 45.8°C, and 891 hours (10.17%) met the wet-hour definition. Same-hour temperature–humidity Pearson correlation was −0.58. These statistics describe the reference grid and period. The retrospective bundle contains 8,760 feature origins, 55 feature columns, 11 nonconstant training features and 1,257,648 horizon-label rows.

## 4. Models and evaluation

The study compared release-aware seasonal naive and persistence with Statsmodels SARIMAX, Random Forest and CPU LSTM. It used chronological train, validation and holdout partitions, expanding walk-forward folds, 24-hour boundary purges, pre-origin feature availability and training-only preprocessing. All 36 files for 18 frozen fits passed integrity checks. Every supported fit returned the exact +1h through +24h grid. The fitted retrospective models use calendar inputs because the available finalized ERA5 data could not supply point-in-time short weather lags.

| Output | Lowest pooled held-out error | Seasonal-naive error |
|---|---:|---:|
| Temperature | LSTM, 2.767°C RMSE | 15.420 |
| Relative humidity | Random Forest, 8.811 percentage-point RMSE | 15.061 |
| Precipitation amount | SARIMAX, 0.038 mm RMSE | 1.041 |
| Wet-hour probability | SARIMAX, 0.00641 Brier | 0.29270 |
| Wind speed | LSTM, 2.603 km/h RMSE | 4.338 |
| Wind direction | LSTM, 56.63° circular MAE | 102.35 |

The pooled comparisons include repeated valid hours across horizons. Evaluation covers RMSE, MAE and R² where defined, Brier and calibration for probability, and shortest-arc error for wind. Calm hours are excluded from bearing evaluation. The +24h rain slice contained 14 wet hours across 1,290 predictions in two spells. SARIMAX’s Brier score was 0.01295 versus 0.01085 for always dry. All three fitted families had zero recall at threshold 0.5. This blocks operational rain claims even where pooled values look favorable.

The first walk-forward fold lacked sufficient released training data and one humidity SARIMAX fold did not converge. Both are recorded as unavailable. The nominal 100-day finalized ERA5 lag left historical validation labels unavailable at the decision cutoff. No model was promoted. A new prospective study needs timely labels, independently eligible weather references, pre-registered cutoffs, paired baselines and sufficient independent wet events. Numerical ML AQI and UV remain disabled.

## 5. LangGraph, alert quality and LLM fallback

One graph implements Forecast, Alert, Weather Report and Drift through eight stages: supervisor, acquisition, quality, forecast, verification, screening, drift and report. The private Lahore OpenWeather run completed all eight stages. Its validated forecast retained the provider origin. Experimental replay skips acquisition and screening. Unresolved requests route to an unavailable report. Metadata records scope, outcome, decision codes and measured execution latency. A local two-call Random Forest benchmark previously measured 7.19 s cold and 0.067 s warm for the experimental six-output replay. These are workstation measurements, not a hosted performance target.

A separate local ledger export contained two unavailable private-review runs with a 14.87 ms median graph time and five experimental replays with a 54.23 ms median. The unavailable runs did not measure live provider performance. Neither group is large enough to characterize service latency or availability.

Screening uses currently eligible, expiring evidence. Tests verify threshold timing, exclusion of expired evidence, provenance checks, and model-estimate advisory caps. External forecasts and retrospective replay cannot raise screening flags. The current endpoints do not enable EPA numerical AQI or UV hazard rules. Coverage and latency telemetry do not establish field alert precision, recall, calibration or safety. There is no warning dispatch or automated publication.

Reports are assembled from validated facts. An optional explicitly approved Groq request chooses a fixed style ID and does not supply numeric weather facts or tool actions. Tests exercise missing credentials, rate limits, malformed output and unrecognized style IDs with deterministic fallback. Only measured usage is surfaced, and wording details are linked to the matching run. No new live Groq probe or account quota verification was part of the final submission check.

## 6. Drift, explainability and durable records

Local SQLite holds sanitized execution decisions, timing and failures, with city, task and domain isolation. The retrospective monitoring pipeline separates data-quality counts, reference-feature distribution checks and matured paired model errors. It uses descriptive KS distance for six calendar inputs and minimum sample and event gates for performance. Prior +24h references showed retrospective degradation in humidity and precipitation. Rain remained insufficient for a drift verdict. Operational drift and retraining remain blocked.

TreeSHAP reconstructed the raw frozen Random Forest output for five scalar targets over 24 points each, with maximum additivity residual about `2.0e-13`. Displayed mean absolute contributions summarize that explained sample. Circular bearings, SARIMAX/LSTM attribution, numerical AQI and UV have no validated explanation in this release.

Supervised Free-tier Hopsworks acceptance verified six original offline group versions and three views, plus the registry v2 and forecast cache v1 addendum. Earlier synthetic readback verified four observations and 120 feature rows with no duplicate inserts on identical replay. Cache validation used marked fixture records. Local readers reject synthetic inputs and cross-city keys. Legacy v1 views do not provide production-grade synthetic exclusion for arbitrary direct vendor queries. Real provider archive retention, production registry promotion, the cloud Forecast Ledger and distributed refresh ownership remain gated. Streamlit process-local state does not persist reliably across restarts.

## 7. Operational engineering and submission verification

| Challenge | Resolution or current limit |
|---|---|
| Source data rights and incompatible scales | Restricted writes remain closed. The live profile requires explicit approval and product provenance. Provider access is distinct from public display and persistence rights. |
| Leakage, local time and incomplete evidence | UTC label joins, issue-time eligibility, purged splits, split-fitted preprocessing and DST-aware display. Incomplete or unsupported observations stay missing. |
| Cache and concurrent load | City-local locks and bounded caches, source-age checks, version-aware keys and a single replay slot per process. Distributed shared quotas remain open. |
| Repeat credential-scanner issue | The redaction regression builds its synthetic credential-shaped input at runtime in both workspaces. The scanner remains enabled on ordinary source and the staged tree. |
| Infrastructure and reproducibility | Python 3.11 hash-locked Linux CI, CPU-oriented local model profile, versioned runtime contracts and isolated local review. Windows AppTest may emit a temporary-directory cleanup warning after passing under the restricted token. |

CI uses read-only repository permissions and runs Ruff, dependency validation, offline pytest, smoke and schema checks. Ten external integration checks are intentionally opt-in. The hourly, training and backfill workflows are manual planning templates. There is no active production schedule. The public source package excludes local archives, model binaries, logs, secrets, SQLite and temporary data.

Final local verification on Python 3.11 returned **569 passed and 10 skipped** in both the development workspace and the clean publication environment. Ruff, formatting checks for the changed Python files, `pip check`, release scanning and application smoke checks passed. Both pytest runs exited successfully with a Windows temporary-directory cleanup warning during shutdown. The ten opt-in checks require separate authorization and external configuration.

The observed GitHub baseline was `05fb51fdd557d9e35b81a1c4887f49538e718647` with [successful CI](https://github.com/azwar-ml/10pearls/actions/runs/51400297139). Fresh public HTTP checks returned 200 and a Streamlit shell for the root and all nine additional routes. Chrome rendered Weather Overview, the ten navigation links, the demonstration banner and the portfolio link. The host still showed the earlier footer copy, and its exact build revision was unverified. Prior local browser checks covered all ten pages in light, dark and compact layouts. The GitHub README was preserved at its existing blob. This submission does not change dashboard source styling, branding or the deployment URL.

## 8. Release decision

The implementation is suitable for submission as a documented end-to-end platform with a public demonstration and private engineering evidence. Public provider acquisition, live operational forecasts, population-level alert quality, automated retraining and cloud monitoring remain separate validation and release gates. None of those capabilities is claimed as operational. The submission revision is prepared for an ordinary fast-forward push after final review. No production settings or remote content were changed during preparation.
