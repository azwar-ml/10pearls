# AgentWeather on Streamlit Community Cloud

[Current hosted dashboard](https://agent-weather-by-azwar.streamlit.app/)

The public release profile uses labeled demonstration data. Its dashboard has no provider credentials, live weather binding, private historical archive, model files, execution ledger or operational logs. It does not perform production inference, alert dispatch, scheduled ingestion or retraining.

## Free hosting setup

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and connect GitHub if required. Grant access to the intended repository only. Choose the free Community Cloud workspace and stop if any payment or upgrade prompt appears.
2. Select **Create app**, use an existing repository, and choose `azwar-ml/10pearls`, the reviewed publication branch `main`, and `dashboard/app.py`. Request `agentweather` as the subdomain if available. Verify the branch head is the accepted commit before continuing.
3. In **Advanced settings**, pick **Python 3.11** and enter the following top-level settings in the hosted Secrets field. These are nonsecret switches. No provider keys are required.

```toml
APP_ENV = "production"
AGENTWEATHER_PUBLIC_DEMO = "true"
AGENTWEATHER_DASHBOARD_MODE = "demo"
LLM_ENABLED = "false"
LOG_TO_FILE = "false"
```

4. Deploy only the demonstration profile. Check that every page shows demo provenance, that the private historical replay is absent, and that the author link goes to `https://azwarwaqar.me/`. Record the actual URL, commit and hosted checks. The preferred URL is not a deployment claim.

The app starts from the repository root and loads its first-party package from `src/`. Community Cloud finds `dashboard/requirements.txt` alongside the entry point. It references the hash-locked Linux x86-64 runtime in `requirements-cloud.lock`. The host does not install PyTorch, SHAP, a Hopsworks SDK or a scientific model inventory for the demo. A source-only starter may also be run on local Windows using the development dependencies. [App dependencies](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies) · [File layout](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization) · [Hosted settings](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management)

## Provider approval

Keep the current Streamlit Secrets in demo mode. The production adapter denies private provider, archive, registry and telemetry access. For a loopback-only OpenWeather session, an operator can set `PRIVATE_OPENWEATHER_SNAPSHOT_APPROVED=true` in the ignored local environment after confirming the exact products, display rights and ephemeral cache rights. The switch defaults to false. The private review pathway limits configured cities and caches only OpenWeather snapshots for at most 30 minutes. Each value is still checked against its source expiry. Failed or empty results wait five minutes before retry. AQICN is excluded from the dashboard snapshot cache. [OpenWeather product guidance](https://openweathermap.org/guide) · [AQICN terms](https://aqicn.org/api/tos/)

A future hosted provider release requires documented rights for the exact account and products, an approved binding that preserves per-product source metadata and expiry, and hosted verification of isolation, rate limits and spending caps. API credentials would belong in Streamlit Secrets for that approved release. Public operational models, numerical ML-based AQI/UV, automatic retraining, schedules and alert dispatch remain gated.

## Hosted acceptance and rollback

Verify all ten routes in both themes. Check the footer and portfolio link, keyboard navigation, mobile and desktop width, independent city selections in two sessions and clear demo labels. Record cold start and resource observations in the hosting dashboard, test rapid page navigation for static-response errors, and check that refresh and search do not call providers. Confirm that wrong or missing public-mode configuration leaves the live service unavailable in the production environment.

The host follows the configured branch. Review each update before pushing to it. When startup, provenance or security checks fail, stop sharing the affected app and restore an approved demo-only revision through a normal Git revert. Keep local archive assets and credentials out of the hosted checkout. Streamlit Community Cloud does not guarantee persistence of local application files. [Editing a hosted app](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/edit-your-app) · [Storage and connections](https://docs.streamlit.io/develop/concepts/connections/connecting-to-data)
