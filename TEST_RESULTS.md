# Packaging verification

- Four automated tests passed: hourly completeness/aggregation, spell length, threshold-frequency monotonicity, causal feature construction.
- Python files compile and dashboard JavaScript passes node --check.
- Workflow YAML parses.
- Synthetic 1986–2026 model integration passed: 15 horizons, 30 effective-lead validation rows, nested threshold probabilities and consistent prediction interval.
- Full one-location integration with mocked history and independent forecast feeds passed: generated forecast JSON, SEAS5 weekly series, archive and daily bulletin.
- No synthetic outputs are included in the deliverable.
- Live CDS, ECMWF/Open-Meteo, NOAA, GitHub Pages deployment, and SMTP were not exercised: external credentials, data and repository access are required.

## Cloud revision verification
- Six core/cloud tests passed (including mocked historical bootstrap and source labels); one xarray extraction test was skipped locally because xarray is not installed. The GitHub workflow installs xarray before running tests.
- Python compilation, workflow YAML parse, and dashboard script syntax passed.
- Synthetic 1986–2026 model integration passed: 15 daily forecasts, 9 rolling 7-day windows with nested threshold probabilities, 30 effective-lead historical evaluation rows.
- No real observed or forecast data is bundled. Live EDH, direct CDS ARCO, Google ARCO, Open-Meteo, NOAA, email and Pages require external API/network access; these calls were not live-tested in this environment. Cloud URLs/authentication follow published provider documentation.
