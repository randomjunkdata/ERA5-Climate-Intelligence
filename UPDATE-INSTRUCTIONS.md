# ERA5 Climate Intelligence: GitHub update
Temperature-only upgrade. The public dashboard has no V8 · CONTINUOUS CLIMATE RESEARCH banner.

## Before starting
Keep the existing repository and its main branch. Do NOT delete or replace the following:
- data/era5_daily.csv and data/source_status.json
- state/archive/ and any existing forecasts
- config.json (your existing city coordinates and provider configuration)
- ingest.py, cloud.py, model.py, research.py, benchmark.py
- GitHub secrets, repository variables, Pages settings

This patch assumes the V7 Cloud project structure and corrected ingest.py already installed. The current local copy has no live ERA5 dataset; the synthetic tests do not represent real forecast quality.

## Upload the seven files
Extract the ZIP. Upload each file to the exact path on the main branch:

| Path | Action |
| --- | --- |
| temperature_v8.py | Create new file at repository root |
| run.py | Replace existing root file |
| requirements.txt | Replace existing root file |
| email_report.py | Replace existing root file |
| docs/index.html | Replace inside docs, not at repository root |
| tests/test_temperature_v8.py | Create inside tests |
| .github/workflows/daily.yml | Replace existing workflow in its folder, not at repository root |

You may upload the four root files together using Code > Add file > Upload files. For the other three, navigate into the matching folder first, or open the existing file and edit it in the browser. Do not upload the ZIP itself, or a containing V8-update folder. UPDATE-INSTRUCTIONS.md is for you and need not be uploaded.

Suggested commit message: Upgrade daily temperature forecasting and verification

## Configuration
No required changes to config.json. The new code uses a fixed 21-day horizon and up to 35 effective leads (21 days plus ERA5 latency), rather than the old V7 forecast_days and max_effective_lead settings. You can update these two old fields to 21 and 35 for clarity, without changing the other values.
Keep benchmark_enabled and seasonal_enabled true if you want the independent ECMWF comparison and seasonal outlook. Their API availability is checked at runtime. Existing SMTP secrets and EMAIL_TO are reused by the daily email.

## Run
After all seven uploads are committed:
1. Open the repository's Actions tab (not Settings > Actions).
2. Choose Daily temperature intelligence.
3. Select Run workflow, main branch; leave bootstrap unchecked because history already exists.
4. Wait for the research and deploy jobs. The first new run trains the reference and operational models anew; later runs also refit deterministically at their scheduled available-data cutoffs. The runner's duration depends on dependencies and data.
5. Open https://randomjunkdata.github.io/ERA5-Climate-Intelligence/ or the URL in the deploy job.

The daily schedule remains 02:35 UTC / 08:05 India time. GitHub scheduling can be delayed. The workflow saves the new archive at state/archive/v8/YYYY-MM-DD.json and the dashboard output at docs/latest.json. Old V7 archives stay untouched. Same-day reruns republish the original V8 issue; new issues begin the next UTC day. No bootstrap or upload to Drive is required when existing ERA5 data is complete.

## What changes
- Daily maximum/minimum forecasts for the next 21 days; the missing ERA5 interval is not treated as observations.
- 1986 onward historical database; fixed 1986–2025 complete-year normal.
- Research models train through 2020, select weights on 2021–2023, calibrate residual ranges in 2024–2025 and test on 2026 targets. Operational models update the training cutoff weekly (statistical/tree) or monthly (neural) as eligible ERA5 arrives. Historical test scores are based on fixed research models, not the operational refits.
- Climatology, Persistence, Ridge, Random Forest, Extra Trees, Gradient Boosting, XGBoost, LightGBM, MLP, LSTM and GRU, plus fixed-weight and adaptive ensembles. Availability is listed per issue.
- Daily adaptation uses only verified archived predictions and waits for at least 15 distinct matched target dates per horizon group and variable. It learns from recent bias and error and reports performance without rewriting predictions.
- Estimated 80% ranges and 44/45°C daily threshold probabilities use historical residuals; these estimates are approximate for evolving models and are not safety warnings. Zero sampled crossings does not mean risk is impossible.
- Existing ECMWF Tmax and seasonal forecasts remain independent optional comparisons, using the original benchmark.py. Existing email configuration remains unchanged.
- Three principal charts with plain-language interpretation; other research details are expandable.

## Tested
- Seven locally installed model candidates fitted on synthetic daily data, including scheduled operational training cutoffs, 21-day date alignment, max/min ordering and heat probability monotonicity.
- Ten automated tests ran: nine passed, one existing optional/integration test skipped.
- Dashboard JavaScript syntax and populated/pending verification rendering tested with synthetic JSON.
- XGBoost, LightGBM, LSTM and GRU require additional libraries installed by the GitHub workflow; these four were not executed in the local environment. Their availability will be reported in the model list/status of the actual issue. If the optional CPU Torch installation fails, the workflow can continue with the other available models.
- Live ERA5, real ECMWF API responses, GitHub deployment and email delivery have not been verified from this workspace. Review the Actions log and dashboard after your first run.
