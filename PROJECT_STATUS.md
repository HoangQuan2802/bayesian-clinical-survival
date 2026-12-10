# Project Status

## Current phase
Cox baseline complete. Next: Bayesian Weibull AFT model.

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

## Next step
Specify priors and implement the Bayesian Weibull AFT model in PyMC.