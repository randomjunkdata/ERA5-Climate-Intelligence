# ERA5 Climate Intelligence V7 — Temperature Research

**Multivariate Daily Climate Dynamics and Anomaly-Based Sequential Forecasting — Release 1 (temperature only)**

A GitHub Actions research pipeline and plain-language GitHub Pages dashboard for Delhi (28.75°N, 77°E grid), Bahraich (27.75°N, 81.25°E), and Varanasi (25.25°N, 83°E). No fictitious forecasts are included. Solar radiation, rainfall, soil moisture, and other predictors are deliberately excluded for this release.

## What the dashboard reports

- 15 future daily maximum temperature estimates with empirical 80% prediction intervals; 44°C and 45°C daily exceedance probabilities, separate peak temperature and peak probability dates.
- Independent ECMWF IFS 15-day feed via Open-Meteo (provider horizon includes today, so the final V7 day may have no comparison); ECMWF SEAS5 seasonal ensemble mean via separate API. Both are benchmarks, never ML inputs.
- Daily temperature movement and anomalies; rolling 3/7/14/30 day features; historical analogues, similar sequences and subsequent peaks.
- March–August frequency–duration–intensity curves, annual peaks and counts; weekly historical probabilities and 2027 risk calendar; NOAA ONI descriptive warm/cold/neutral comparisons.
- Historical validation plus real-time archive verification and paired ECMWF comparison, rolling 7/30/90-day metrics by lead, revisions for the same target date.
- Interpreted daily email bulletin and machine-readable JSON; dashboard is static with no server.

## First run — GitHub

1. Extract this ZIP. Create a repository (e.g. `era5-climate-intelligence-v7`) under your GitHub account. Upload **all** files including the hidden `.github/workflows/daily.yml`. Use a private repository initially if operational research is sensitive; check whether your plan supports Pages for private repositories. A Pages publication may be public even from a private repository: check access before enabling.
2. Add at least one repository secret under **Settings → Secrets and variables → Actions**:
   - `EDH_API_KEY`: sign in at [Earth Data Hub](https://earthdatahub.destine.eu/) and generate your API key. This supplies historical ERA5 directly using Zarr v3, without requesting CDS jobs.
   - `CDS_KEY`: optional if using EDH; recommended for faster point time-series and daily refresh. Sign in at [CDS](https://cds.climate.copernicus.eu/), accept the ERA5 time-series terms, and generate an API token. The code uses the direct geo-chunked Zarr endpoint, **not** cdsapi or queued downloads. You may use this key alone for both history and daily data.
   - Google ARCO ERA5T is a public anonymous fallback for recent gaps (maximum 45 days), not a Google Drive account. Set repository variable `ENABLE_GOOGLE_ARCO=false` to disable it. The global Google chunks can be bandwidth-intensive; prefer the direct CDS ARCO point store.
3. Open **Actions → V7 daily temperature intelligence → Run workflow**, select the default branch, enable **bootstrap**, and click Run workflow. The workflow reads 1986 onward directly from the cloud. It checkpoints completed data in GitHub; if incomplete, rerun bootstrap. Earth Data Hub is monthly, whereas ERA5T comes with a roughly five-to-seven-day inherent lag, so a fresh historical archive does not guarantee today's actuals. Existing V6 daily data can optionally be reused by uploading a compatible CSV to `data/era5_daily.csv` (no Drive needed). Do not mix different grids or temperature definitions.
4. In Settings → Actions → General, enable workflow write access if needed. Under Settings → Pages choose **GitHub Actions** as source. The workflow commits only small derived daily observations, archived forecast JSON, and reports to the default branch. Do not enable branch rules that reject this bot's writes unless you adapt persistence.
5. To enable external forecasts, review API [terms](https://open-meteo.com/en/terms) and set `benchmark_enabled` and `seasonal_enabled` to true in `config.json`. Free hosted access is intended for non-commercial use; institutional insurance usage may require permission or an appropriate subscription. With a commercial subscription, set `OPEN_METEO_API_KEY` as a secret and verify the provider's supported customer endpoints. If an API call fails the report marks that layer unavailable rather than inventing a value.
6. Run the workflow manually, then inspect Actions logs and the Pages link. Set repository variable `DASHBOARD_URL` to the actual link.
7. Email is opt-in. Add GitHub Actions **secrets** `SMTP_HOST`, `SMTP_USER`, `SMTP_PASSWORD`, `EMAIL_TO` and optional variable `SMTP_PORT` (default 465, SSL). For Gmail, use an app password where enabled, not your primary account password. Set recipients only after obtaining approval. The workflow sends a bulletin when these settings are present; a manual rerun may resend the bulletin. No email is sent otherwise.
8. Daily schedule is **08:05 IST** (02:35 UTC). GitHub Actions schedules are best-effort, and cloud-provider availability may delay the actual bulletin. The same day's first archive is immutable; subsequent runs republish it.

## Local operation

```bash
pip install -r requirements.txt
python -m unittest discover -s tests
# Set EDH_API_KEY and/or CDS_KEY in the environment (never in code).
python ingest.py --bootstrap
python run.py
python -m http.server 8000 --directory docs
```
Open http://localhost:8000. For routine updates use `python ingest.py` (without bootstrap). If recent data are delayed, run with saved history and inspect data-age warnings. Do not put synthetic test data in data/era5_daily.csv. Daily files are UTC days, based on 24 complete hourly samples, Celsius, source ERA5 only. Coordinate selection is grid-point based, not district average.

## Research design and limitations

| Part | Specification |
|---|---|
| Features | ERA5 t2m daily max/min/mean, training climatology anomalies, 3/7/14/30-day trailing trends and rolling means, calendar seasonality |
| Forecast | Direct pooled effective leads 1–30, intended to cover publication lag plus 15 future days |
| Model selection | Historical climatology, persistence, ridge regression and histogram gradient boosting. Train 1986–2015; select on March–August 2016–2020; calibrate on 2021–2023; holdout 2024 onward. Fixed fit avoids contamination by holdout data. Baselines may legitimately win. |
| Uncertainty | Empirical residual distribution by effective lead and heat/non-heat season. Median, 10th/90th percentiles and fraction ≥ threshold. Values are not calibrated by independent event rarity classes; test Brier scores, frequency bins and interval coverage before operational use. A reported 0% is no qualifying residual in the sample, not proof of impossibility. |
| Data latency | Conservative six-day minimum historical cutoff, effective lead displayed; if missing data push effective lead beyond 30, forecast is omitted. ERA5T can later be revised. Historical final reanalysis is only an approximation of operational vintage; live archives provide genuine retrospective verification. Direct ARCO refreshes a 120-day overlap for ERA5T revisions; EDH refreshes its tail when its archive advances. Google is provisional and limited to recent gaps. Provider labels and completeness are recorded in data/source_status.json and the CSV. |
| Verification | Against ERA5 same grid/UTC day and historical target definition. IFS API maximum may involve interpolation/downscaling and is not exactly equivalent spatially or temporally. Use paired targets at same retrieval snapshot; source initialization metadata is not guaranteed by API. Not station observations. |
| Peak probabilities | Highest probability on an individual day; not probability of any event over whole window. Peak date is date of maximum point forecast, not probabilistic peak date. Rolling seven-day forecast probabilities use matched residual paths across leads, not independent daily probabilities. Their historical calibration is not separately validated. |
| Seasonal | Weekly historical frequencies (complete March–August seasons, 7-day blocks from March 1; final block 2 days) mapped to 2027, **not** day-specific seasonal ML forecasts. SEAS5 weekly mean of ensemble daily maxima separately compared with ERA5 seasonal normal; no member-based threshold probabilities yet. Seasonal model biases and long lead uncertainty require hindcast calibration. Beyond provider availability, outputs remain empty. |
| ENSO | NOAA MAM ONI association using ±0.5°C threshold; not official event declaration, not a predictor, no causal conclusions. |
| Frequency | Average exceedance days per season, any exceedance fraction, consecutive spells, yearly severity and weekly multiple-day events. Historical estimates do not directly determine insurance payout or pricing. |
| Validation | No real forecast skill established during packaging. Unit tests and synthetic model smoke test verify mechanics, not predictive performance. Do not use for safety warnings or underwriting without external validation and appropriate domain review. |

A later release should add radiation and rainfall as controlled ablation experiments, then compare neural models and recalibrate with full rolling-origin evaluation, verify local station temperatures, introduce SEAS5 hindcast-calibrated member probabilities, account for data revisions, and investigate changing climate risk. No promise of 90% accuracy.

## Sources

- [Earth Data Hub hourly ERA5](https://earthdatahub.destine.eu/collections/era5/datasets/era5-single-levels-atmosphere)
- [Copernicus direct ARCO Zarr](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels-timeseries?tab=analysis_ready_data)
- [Google ARCO ERA5](https://github.com/google-research/arco-era5)
- [ERA5 hourly point time-series](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels-timeseries)
- [ERA5 documentation and availability](https://confluence.ecmwf.int/pages/viewpage.action?pageId=185081924)
- [ECMWF 15-day forecast API](https://open-meteo.com/en/docs/ecmwf-api)
- [ECMWF SEAS5 seasonal forecast API](https://open-meteo.com/en/docs/seasonal-forecast-api)
- [NOAA historical ONI](https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/enso/oni/v5/)
- [GitHub Pages publishing workflow](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)

Attribute Copernicus/ECMWF, Open-Meteo and NOAA in distributed reports; review applicable source and service terms.
