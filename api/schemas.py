"""Request and response formats of the API."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PatientProfile(BaseModel):
    """Patient information available on study day 3."""

    # Unknown fields are rejected, so typos do not pass silently.
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "age": 65, "sex": "male", "dzgroup": "COPD", "num_co": 2,
                "diabetes": True, "dementia": False,
                "meanbp": 80, "crea": 1.2, "alb": 3.0, "wblc": 10.5,
            }
        },
    )

    age: float = Field(ge=18, le=120, description="Age in years")
    sex: Literal["male", "female"]
    dzgroup: Literal[
        "ARF/MOSF w/Sepsis", "CHF", "COPD", "Cirrhosis",
        "Colon Cancer", "Coma", "Lung Cancer", "MOSF w/Malig",
    ]
    num_co: int = Field(ge=0, le=15, description="Number of comorbidities")
    diabetes: bool
    dementia: bool
    # Lab values are optional because they are not always measured.
    meanbp: float | None = Field(None, gt=0, le=300, description="Mean blood pressure (mmHg)")
    crea: float | None = Field(None, gt=0, le=30, description="Serum creatinine (mg/dL)")
    alb: float | None = Field(None, gt=0, le=7, description="Serum albumin (g/dL)")
    wblc: float | None = Field(None, ge=0, le=300, description="White blood cells (thousands)")


class HorizonPrediction(BaseModel):
    day: int
    survival_probability: float
    credible_interval_95: tuple[float, float]


class SurvivalCurve(BaseModel):
    days: list[int]
    mean: list[float]
    lower: list[float]
    upper: list[float]


class PredictionResponse(BaseModel):
    model_version: str
    model_type: str
    prediction_origin: str
    predictions: list[HorizonPrediction]
    curve: SurvivalCurve
    warnings: list[str]
    intended_use: str