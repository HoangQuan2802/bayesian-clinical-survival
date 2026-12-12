# SurvivalAI: Bayesian Clinical Survival Prediction

[![CI](https://github.com/HoangQuan2802/bayesian-clinical-survival/actions/workflows/ci.yml/badge.svg)](https://github.com/HoangQuan2802/bayesian-clinical-survival/actions/workflows/ci.yml)
[![CD](https://github.com/HoangQuan2802/bayesian-clinical-survival/actions/workflows/cd.yml/badge.svg)](https://github.com/HoangQuan2802/bayesian-clinical-survival/actions/workflows/cd.yml)

Predicts the survival probability of seriously ill hospitalized adults **with an
honest measure of uncertainty**, using a Bayesian Log-Normal AFT model fitted with
MCMC (NUTS), served through FastAPI and Streamlit.

> **Research and education only. Not for clinical decisions.**

![Patient survival curve](docs/figures/streamlit_patient_survival_1.png)

## What it does

Given a patient's profile on study day 3, the system returns:

- survival probability at 30, 90, and 180 days,
- a full survival curve with a 95% credible band,
- warnings when the prediction deserves extra caution.

![Warning for a Coma patient](docs/figures/streamlit_patient_survival_2.png)

## Architecture

```mermaid
flowchart LR
    subgraph Training["Training (local)"]
        A[SUPPORT2 data] --> B[Cohort and split]
        B --> C[Preprocessing]
        C --> D[Models]
        D --> E[Evaluation and MLflow]
        E --> F[Quality gate]
    end
    F --> G[(model_bundle)]
    subgraph Serving["Serving (Docker)"]
        G --> H[FastAPI]
        H --> I[Streamlit app]
    end
    I --> J((User))
```

No MCMC runs at prediction time: the API reads saved posterior samples.

## Data

[SUPPORT2](https://archive.ics.uci.edu/dataset/880/support2) from the UCI Machine
Learning Repository. Raw data is downloaded by script and is not stored in this
repository. See the dataset page for terms and citation.

| Item | Value |
|---|---|
| Patients | 9,105 downloaded, 8,967 eligible |
| Prediction origin | Study day 3 |
| Event | Death (67.6%), the rest are right-censored |
| Split | 70 / 15 / 15, stratified by event |
| Features | age, sex, disease group, comorbidities, diabetes, dementia, mean blood pressure, creatinine, albumin, white blood cells |

Only information available on day 3 is used, to avoid data leakage.

![Survival by disease group](docs/figures/km_by_disease_group.png)

Curves differ strongly between disease groups and cross each other, which breaks the
proportional hazards assumption of the standard Cox model.

## Results

Test set (1,346 patients), used once after the final model was chosen on validation
data. C-index: higher is better. Brier score and IBS: lower is better.

| Model | C-index | Brier 30 | Brier 90 | Brier 180 | IBS |
|---|---|---|---|---|---|
| Kaplan-Meier (baseline) | 0.500 | 0.197 | 0.236 | 0.249 | 0.225 |
| Cox PH | 0.648 | 0.186 | 0.218 | 0.223 | 0.207 |
| Cox stratified | 0.653 | 0.170 | 0.207 | 0.219 | 0.197 |
| Random Survival Forest | 0.657 | 0.170 | 0.204 | 0.217 | **0.195** |
| Bayesian Weibull (shared shape) | 0.647 | 0.189 | 0.220 | 0.225 | 0.210 |
| Bayesian Weibull (group shape) | 0.648 | 0.179 | 0.214 | 0.224 | 0.204 |
| **Bayesian Log-Normal (final)** | 0.649 | 0.177 | 0.211 | 0.222 | 0.201 |

**The final model is not the most accurate one.** Its IBS is about 3% higher than
Random Survival Forest, and discrimination is modest for every model. It was chosen
because it gives credible intervals for individual patients.

### Calibration (validation set)

![Calibration at 90 days](docs/figures/calibration_90.png)

### Posterior predictive check (training data)

![Posterior predictive check](docs/figures/posterior_predictive_lognormal.png)

The model follows most groups well but underestimates early deaths for Coma,
MOSF with malignancy, ARF/MOSF with sepsis, and cirrhosis.

## Uncertainty

![Uncertainty by subgroup](docs/figures/uncertainty_by_subgroup.png)

Smaller subgroups generally get wider intervals. For example, patients with dementia
have an average 90-day interval width of 11.8 points, against 6.8 without.

A narrow interval does **not** mean the prediction is right. For Coma patients the
model predicts 42% survival at 90 days while 23% was observed, an error about twice
the interval width. Credible intervals cover parameter uncertainty, not wrong model
assumptions.

## Quick start

Requires Docker.

```bash
git clone https://github.com/HoangQuan2802/bayesian-clinical-survival.git
cd bayesian-clinical-survival
docker compose up --build
```

- Web app: http://localhost:8501
- API documentation: http://localhost:8000/docs

To run only the API from the published image:

```bash
docker run --rm -p 8000:8000 ghcr.io/hoangquan2802/survivalai-api:v1.0.0
```

## API

![API documentation](docs/figures/api_docs.png)

| Endpoint | Purpose |
|---|---|
| `GET /health` | Service status |
| `GET /model-info` | Model version, features, test metrics |
| `POST /predict` | Prediction for one patient |

Example request:

```json
{
  "age": 65, "sex": "male", "dzgroup": "COPD", "num_co": 2,
  "diabetes": true, "dementia": false,
  "meanbp": 80, "crea": 1.2, "alb": 3.0, "wblc": 10.5
}
```

Response (shortened, without the full curve):

```json
{
  "model_version": "1.0.0",
  "predictions": [
    {"day": 30, "survival_probability": 0.9098, "credible_interval_95": [0.8865, 0.9303]},
    {"day": 90, "survival_probability": 0.8123, "credible_interval_95": [0.779, 0.843]},
    {"day": 180, "survival_probability": 0.7258, "credible_interval_95": [0.6865, 0.7618]}
  ],
  "warnings": []
}
```

## Reproduce the training

Python 3.11.

```bash
pip install -r requirements.txt

python -m src.data.ingestion
python -m src.data.preprocessing
python -m src.data.features

python -m src.models.cox
python -m src.models.cox_stratified
python -m src.models.random_survival_forest
python -m src.models.bayesian_weibull
python -m src.models.bayesian_weibull --group-shape
python -m src.models.bayesian_lognormal

python -m src.evaluation.evaluate --split validation
python -m src.evaluation.calibration
python -m src.evaluation.evaluate --split test
python -m src.evaluation.uncertainty

python -m src.utils.mlflow_tracking
python -m src.utils.artifacts
```

Experiments are tracked with MLflow:

![MLflow runs](docs/figures/mlflow_runs.png)

## Testing and CI/CD

```mermaid
flowchart LR
    A[Push or pull request] --> B[CI: lint, tests, build, smoke test]
    C[Version tag] --> D[CD: tests, model checks, build, smoke test]
    D --> E[(GitHub Container Registry)]
```

Tests cover cohort building, survival-function properties, the censored likelihood
(checked against SciPy), the API, and the release checks. A release is blocked if the
model files were modified, MCMC did not converge, or the model does not beat
Kaplan-Meier.

## Limitations

- Data was collected in US hospitals from 1989 to 1994; care has changed since.
- One dataset only, with no external validation.
- Discrimination is modest (C-index about 0.65).
- Early mortality is underestimated for some disease groups, especially Coma.
- Subgroups in the test set are small.
- Publishing images is not a production deployment: there is no authentication or
  monitoring.

## Documentation

- [Model card](docs/model_card.md)
- [Data card](docs/data_card.md)

## Beyond healthcare

The same time-to-event approach with censoring and uncertainty applies to customer
churn, equipment failure, loan default, and employee attrition.

## Project structure

```text
api/            FastAPI service
app/            Streamlit web app
src/            data, models, evaluation, inference, utilities
model_bundle/   approved model used for serving
notebooks/      exploration and Bayesian diagnostics
tests/          automated tests
docs/figures/   figures
```
## License

Code is released under the [MIT License](LICENSE). The SUPPORT2 data has its own
terms; see the dataset page.