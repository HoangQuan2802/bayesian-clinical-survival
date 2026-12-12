# Project Status

## Current phase
Release v1.0.0 published. Documentation phase, nearly complete.

## Completed
- Data ingestion, cohort building, EDA, leakage review
- Kaplan-Meier, Cox, stratified Cox, Random Survival Forest
- Bayesian Weibull (shared and group shape) and Log-Normal AFT
- Prior and posterior predictive checks, MCMC diagnostics
- Censoring-aware evaluation, calibration, uncertainty and subgroup analysis
- MLflow tracking and versioned model bundle
- FastAPI service and Streamlit app
- Docker and Docker Compose
- Automated tests, Ruff, CI, and CD to GitHub Container Registry
- README, data card, model card

## Remaining
- LICENSE
- CV summary

## Optional, not started
- DeepHit comparison
- Sensitivity analysis: impute albumin with 3.5 instead of the median
- Calibration by sex and race
- Makefile

## Problem definition
- **Prediction origin:** study day 3 (landmark)
- **Population:** patients still under follow-up after day 3 (n = 8,967; 138 excluded)
- **Target:** `duration` = `d.time` - 3, `event` = `death`
- **Horizons:** 30, 90, 180 days after the prediction origin
- **Censoring:** mainly administrative (follow-up ended 31 Dec 1994); none before day 180

## Features
- Numeric: age, num.co, meanbp, crea, alb, wblc
- Categorical: sex, dzgroup, diabetes, dementia
- Invalid values set to missing: meanbp <= 0 (29 rows), alb > 7 (3 rows)
- Median imputation and standardization, fitted on training data only

## Data split
70/15/15 stratified by event, seed 42: train 6,276 / validation 1,345 / test 1,346.
The test set has been used once. Do not use it for further model changes.

## Model specifications
- **Cox:** standard, and stratified by `dzgroup`
- **Random Survival Forest:** 100 trees, `max_features="sqrt"`, min leaf size 20
- **Weibull AFT:** shared shape, or one shape per disease group
- **Log-Normal AFT (final):** one sigma per disease group

## Priors
- intercept ~ Normal(log 180, 1)
- beta ~ Normal(0, 0.5)
- Weibull shape ~ LogNormal(0, 0.5)
- Log-Normal sigma ~ LogNormal(log 2, 0.5)

## MCMC settings
NUTS (nutpie), 4 chains x 1,000 draws after 1,000 tuning steps, target_accept 0.9,
seed 42.

## Diagnostics
- All Bayesian models: r_hat 1.00, no divergences
- Final model: min bulk ESS 1,483, min tail ESS 2,009
- Group-specific Weibull shape: 0.34 (Coma) to 0.70 (Colon Cancer)

## Model decision (made on validation data)
Bayesian Log-Normal AFT: validation IBS 0.1964 (stratified Cox 0.1943, Weibull group
shape 0.1981) and better 90-day calibration than the Weibull model for high-risk
patients. Chosen for individual credible intervals.

## Test results
IBS: Random Survival Forest 0.195, stratified Cox 0.197, Log-Normal 0.201, Cox 0.207,
Kaplan-Meier 0.225. C-index of the final model: 0.649. Full table in the README.

**Conclusion:** the final model is not the most accurate. Its advantage is
individual-level uncertainty, not accuracy.

## Subgroup findings
- Planned before testing: disease group and age group
- Added later, exploratory: dementia
- Coma survival is overestimated (predicted 0.42, observed 0.23)
- Smaller subgroups generally have wider credible intervals

## Existing artifacts
- `model_bundle/` (committed): posterior samples, preprocessor, schema, config,
  metrics, checksums
- `artifacts/` (local only): full posteriors (`.nc`), fitted models, metric tables
- MLflow database (local only): `mlflow.db`
- Images: `ghcr.io/hoangquan2802/survivalai-api` and `survivalai-app`, tag `v1.0.0`

## Known issues
- Proportional hazards strongly violated for `dzgroup` in the standard Cox model
- Early mortality underestimated for Coma, MOSF with malignancy, ARF/MOSF with
  sepsis, and cirrhosis
- Credible intervals do not cover model misspecification
- No authentication or monitoring in the service
- The first push of each new GHCR package was denied; a re-run succeeded

## Next step
Add a LICENSE, then write the CV summary.