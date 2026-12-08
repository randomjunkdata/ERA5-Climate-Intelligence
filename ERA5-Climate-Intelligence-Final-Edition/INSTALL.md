# ERA5 Climate Intelligence — final temperature edition
This is a patch for the existing V8 GitHub project, not a new repository.

## Upload in exact locations (8 files)
Root:
- NEW climate_metrics.py
- NEW dashboard_export.py
- REPLACE temperature_v8.py
- REPLACE run.py
- REPLACE benchmark.py

Nested:
- REPLACE docs/index.html
- NEW tests/test_climate_metrics.py
- REPLACE .github/workflows/daily.yml

Do not delete data/era5_daily.csv, data/source_status.json, state/archive/, config.json, ingest.py, cloud.py, research.py, model.py, requirements.txt, email_report.py, the existing tests, or GitHub settings/secrets. Existing V8 requirements already include XGBoost/LightGBM; the workflow attempts CPU Torch. Keep benchmark_enabled and seasonal_enabled true if already enabled. Do not upload the enclosing ZIP or INSTALL.md to the repository.

Commit after uploading all changes. Suggested message: Finalise interactive climate intelligence dashboard and verification.

Go to Actions > Daily temperature intelligence > Run workflow > main. Bootstrap unchecked. After research and deploy succeed, visit the existing GitHub Pages URL. Schedule stays 08:05 IST, subject to GitHub delays. Derived explorer data is generated into docs/explorer and published by the Pages artifact; existing ERA5 and forecast archives stay in Git. No historical download is necessary.

If running on the same UTC issue date as an already archived V8 forecast, the dashboard republishes that original issue. The historical calendars, new reference and change points work immediately; new event probabilities and independent 2026 event backtests appear with the next newly generated issue. This is deliberate to prevent rewriting a forecast after issue. Prior V7 archives remain untouched; the archive explorer reads V8 issues with the compatible schema.

## Features
- Overview: historical and current/future calendars, click a date, maximum/minimum and anomaly selectors, recent ERA5, explicit data gap, 21-day forecast and uncertainty, individual AI/ML model selector, ECMWF comparison, optional ECMWF same-day estimate (not observation).
- Historical explorer: every available day from 1986, monthly heatmap, selected monthly anomaly chart, penalised annual mean-shift segmentation (exact optimal partitioning, minimum five complete years) and sequential CUSUM screening for the recent 90 available days. Detected shifts are not causal or official warnings. Bayesian change-point detection is not implemented.
- Extreme temperature risk: historical 44/45°C seasonal frequency, weekly risk calendar, duration curve, independent ECMWF seasonal weekly mean and optional descriptive ENSO context when data are returned. Historical weekly occurrence is not a forecast probability.
- Forecast reliability: historical 2026 and live event scores, POD, FAR, Brier skill versus calendar-day historical frequency; point predictions used for hits/misses, residual draws for probabilities. Live matched candidate-model rankings, forecast error heatmap, fixed vs adjusted errors, original issue archive and CSV download.
- Standard 1991–2020 calendar-day ERA5 normal (no future data in model features). IMD plains temperature criteria applied indicatively, not station-based warnings, and not insurance payout determinations. Reference: IMD forecasting SOP https://mausam.imd.gov.in/imd_latest/contents/pdf/forecasting_sop.pdf ; IMD Palam 1991–2020 table https://mausam.imd.gov.in/newdelhi/mcdata/palam2.pdf .
- Existing ERA5-only model architecture, weekly/monthly operational cutoffs and daily adaptive ensemble retained. LSTM/GRU installation is attempted and errors are surfaced; not guaranteed to run. Same historical test period and model weighting framework as V8.
- Daily email is shorter; original recipients and SMTP settings retained. Current temperature unavailable when no data; next-day AI/ML forecast is clearly labeled.

## Validation
Local tests: 14 ran (13 passed; one pre-existing optional integration test skipped). Synthetic ERA5-shaped integration: seven available model candidates fitted, 21 forecast days, 18 historical event metric rows, monotonic 44/45 probabilities, strict JSON, preserved archive bytes. Synthetic older issue verified: live event scores, matched model ranking, issue-month archive, accuracy grid. JavaScript syntax and data-backed render paths for all four tabs checked in Node (not full visual browser QA). Actual ERA5 dataset, live GitHub execution, optional XGBoost/LightGBM/Torch models, ECMWF and ENSO network endpoints, and email delivery were not available to test locally. The delivered package contains no synthetic data.
