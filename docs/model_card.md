# Model Card: Bayesian Log-Normal AFT

## Model

| Item | Value |
|---|---|
| Version | 1.0.0 |
| Type | Bayesian Log-Normal accelerated failure time model |
| Spread parameter | One per disease group |
| Inference | MCMC with NUTS (nutpie), 4 chains, 1,000 draws after 1,000 tuning steps |
| Priors | intercept ~ Normal(log 180, 1), beta ~ Normal(0, 0.5), sigma ~ LogNormal(log 2, 0.5) |
| Convergence | max r_hat 1.00, min bulk ESS 1,483, 0 divergences |

## Intended use

- Research and teaching: survival analysis, Bayesian inference, and MLOps.

## Out-of-scope use

- Any clinical decision, including treatment, triage, or end-of-life discussions.
- Patients outside the study population (children, outpatients, people who are not
  seriously ill).
- Predictions beyond 180 days in the served application.
- Causal questions. Coefficients describe associations, not treatment effects.

## Performance (test set, 1,346 patients)

| C-index | Brier 30 | Brier 90 | Brier 180 | IBS |
|---|---|---|---|---|
| 0.649 | 0.177 | 0.211 | 0.222 | 0.201 |

Discrimination is modest. Random Survival Forest and stratified Cox have slightly
lower prediction error (see the [README](../README.md#results)).

## Performance by subgroup

90-day survival on the test set. Observed values are Kaplan-Meier estimates.

| Subgroup | Test patients | Predicted | Observed | Mean interval width |
|---|---|---|---|---|
| Colon cancer | 86 | 68.2% | 79.1% | 9.7 points |
| Cirrhosis | 63 | 64.2% | 60.3% | 9.0 points |
| Coma | 79 | 42.1% | 22.8% | 9.5 points |
| MOSF with malignancy | 97 | 37.4% | 36.1% | 8.9 points |
| Lung cancer | 132 | 49.0% | 58.3% | 8.8 points |
| COPD | 148 | 77.2% | 68.9% | 7.0 points |
| CHF | 208 | 78.6% | 87.0% | 6.3 points |
| ARF/MOSF with sepsis | 533 | 65.8% | 59.3% | 5.4 points |
| Age under 65 | 680 | 66.9% | 66.6% | 6.8 points |
| Age 65 and over | 666 | 61.1% | 57.4% | 7.2 points |
| Dementia | 45 | 56.0% | 64.4% | 11.8 points |
| No dementia | 1,301 | 64.3% | 62.0% | 6.8 points |

## Failure modes

- **Coma:** survival is strongly overestimated (42% predicted, 23% observed).
- **Early deaths** are underestimated for Coma, MOSF with malignancy, ARF/MOSF with
  sepsis, and cirrhosis.
- **CHF, lung cancer, and colon cancer:** survival is underestimated by about 9 to 11
  points.
- **Credible intervals** reflect uncertainty about parameters only. Several errors
  above are larger than the interval width.

## Fairness

Performance was checked by disease group, age group, and dementia status. It was
**not** checked by sex or race. This must be done before any use beyond research.

## Safeguards in the service

- Inputs outside valid ranges are rejected.
- Warnings are returned for imputed values, values outside the training range, Coma,
  and dementia.
- Model files are verified by checksum at start-up.
- A release is blocked if MCMC did not converge or the model does not beat
  Kaplan-Meier.

## Updating the model

Retraining is manual. A new model must be exported to `model_bundle/`, pass the
quality gate, and be released with a new version tag.