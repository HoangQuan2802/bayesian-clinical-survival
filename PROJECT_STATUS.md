# Project Status

## Current phase
Bayesian modeling complete. Next: model evaluation on the validation set.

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
The test set has not been used.

## Results so far
- Kaplan-Meier (train): S(30) = 0.727, S(90) = 0.612, S(180) = 0.536, median 245 days
- Cox PH: C-index 0.646 (train), 0.650 (validation)

## Known issues
- Cox PH: proportional hazards strongly violated for dzgroup (max test statistic 183)
- Stratifying by dzgroup resolves it (max 9.9; mild violations remain for age, diabetes)
- Kaplan-Meier curves cross between disease groups, so a Weibull model with a
  shared shape parameter may be misspecified

## Bayesian models
Weibull AFT, NUTS (nutpie), 4 chains x 1,000 draws after 1,000 tuning steps, seed 42.
Priors: intercept ~ Normal(log 180, 1), beta ~ Normal(0, 0.5), shape ~ LogNormal(0, 0.5).

- **Shared shape:** k = 0.48. r_hat = 1.00, no divergences.
- **Group-specific shape:** k from 0.34 (Coma) to 0.70 (Colon Cancer).
  r_hat = 1.00, ESS > 1,600, no divergences.

Posterior predictive checks: the shared-shape model misses the curve shape in
several disease groups. Group-specific shapes fix most of it, but early mortality
is still underestimated for Coma, ARF/MOSF, Cirrhosis, and MOSF w/Malig.

## Next step
adding Random Survival Forest and Bayesian Log-Normal AFT
Compare Cox, stratified Cox, both Bayesian models, random survival forest and Bayesian Log Normal on the validation set
(C-index, Brier score, IBS and calibration).

## Final model decision (made on validation data, before using the test set)
Bayesian Log-Normal AFT with group-specific sigma.

- Validation IBS 0.1964 (best: stratified Cox 0.1943; Weibull group shape 0.1981)
- Better 90-day calibration than the Weibull model for high-risk patients
- Chosen because it provides credible intervals for individual patients
- Limitation: early mortality is still underestimated, mainly for Coma

## Planned subgroup analyses (defined before using the test set)
1. Disease group (dzgroup)
2. Age: under 65 vs 65 and over

## Final test results (test set used once)

| Model | C-index | Brier 30 | Brier 90 | Brier 180 | IBS |
|---|---|---|---|---|---|
| Kaplan-Meier | 0.500 | 0.197 | 0.236 | 0.249 | 0.225 |
| Cox | 0.648 | 0.186 | 0.218 | 0.223 | 0.207 |
| Cox stratified | 0.653 | 0.170 | 0.207 | 0.219 | 0.197 |
| Random Survival Forest | 0.657 | 0.170 | 0.204 | 0.217 | 0.195 |
| Bayesian Weibull (shared shape) | 0.647 | 0.189 | 0.220 | 0.225 | 0.210 |
| Bayesian Weibull (group shape) | 0.648 | 0.179 | 0.214 | 0.224 | 0.204 |
| Bayesian Log-Normal (final) | 0.649 | 0.177 | 0.211 | 0.222 | 0.201 |

**Conclusion:** The Bayesian Log-Normal model discriminates about as well as the
other models and beats the standard Cox model on prediction error, but it is less
accurate than Random Survival Forest and stratified Cox (IBS about 3% higher than
the best). Its advantage is individual-level uncertainty, not accuracy.

## Uncertainty and subgroup analysis (test set)
- Underrepresented patients have wider 95% credible intervals for 90-day survival:
  dementia (n = 200 in training) 11.8 points vs 6.8 points without dementia.
- Intervals generally narrow as subgroup size grows.
- Calibration by subgroup: worst for Coma (predicted 0.42, observed 0.23).
  Age groups are within 4 points.
- Key limitation: credible intervals reflect parameter uncertainty, not model
  misspecification. The Coma error is about twice the interval width.
- Subgroups in the test set are small (45 to 533 patients).