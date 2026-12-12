# Data Card: SUPPORT2

## Source

[SUPPORT2](https://archive.ics.uci.edu/dataset/880/support2), UCI Machine Learning
Repository (dataset 880). It comes from the Study to Understand Prognoses and
Preferences for Outcomes and Risks of Treatments (SUPPORT): seriously ill
hospitalized adults in five US medical centers, 1989-1991 and 1992-1994.
See the dataset page for terms of use and citation.

Raw data is downloaded by `src/data/ingestion.py`, which records a SHA-256 checksum.
It is not stored in this repository.

## Cohort

| Step | Patients |
|---|---|
| Downloaded | 9,105 |
| Excluded: follow-up of 3 days or less | 138 |
| Eligible | 8,967 |

## Target

- **Prediction origin:** study day 3
- **Duration:** `d.time` - 3 (days)
- **Event:** `death` (67.6% of patients); the rest are right-censored
- Censoring is mainly administrative (follow-up ended on 31 December 1994), and no
  patient is censored before day 180

## Population

| Attribute | Value |
|---|---|
| Age, median (quartiles) | 64.8 (52.8 to 74.0) |
| Sex | 56.3% male, 43.7% female |
| Race | 79.0% white, 15.3% black, 3.2% Hispanic, 0.8% Asian, 1.2% other, 0.4% missing |

| Disease group | Share |
|---|---|
| ARF/MOSF with sepsis | 38.5% |
| CHF | 15.4% |
| COPD | 10.8% |
| Lung cancer | 10.1% |
| MOSF with malignancy | 7.6% |
| Coma | 6.2% |
| Colon cancer | 5.7% |
| Cirrhosis | 5.6% |

## Features

| Feature | Meaning | Missing |
|---|---|---|
| `age` | Age in years | 0.0% |
| `sex` | Male or female | 0.0% |
| `dzgroup` | Disease group | 0.0% |
| `num.co` | Number of comorbidities | 0.0% |
| `diabetes`, `dementia` | Comorbidity flags | 0.0% |
| `meanbp` | Mean blood pressure | 0.3% |
| `crea` | Serum creatinine | 0.7% |
| `alb` | Serum albumin | 37.1% |
| `wblc` | White blood cell count | 2.3% |

## Excluded variables

Variables are left out when they are not known on day 3 or would leak the answer,
for example in-hospital death, length of stay, costs, do-not-resuscitate decisions,
and the survival estimates produced by the original study.

Race is not used as a model input.

## Cleaning

- Mean blood pressure of 0 or less (29 rows) and albumin above 7 g/dL (3 rows) are
  treated as missing.
- Missing numeric values are imputed with the training median, then standardized.
- All preprocessing is fitted on the training split only.

## Splits

70 / 15 / 15, stratified by event, random seed 42: 6,276 training, 1,345 validation,
and 1,346 test patients. Patient assignment is recorded in
`configs/split_manifest.csv`.

## Known limitations

- The data is about 30 years old; treatment and survival have changed since.
- It covers US academic medical centers and may not transfer elsewhere.
- The population is mostly white, so performance for other groups is less certain.
- Albumin is missing for more than a third of patients. Median imputation ignores
  the uncertainty this adds.