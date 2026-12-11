"""FastAPI service for the Bayesian survival model."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from api.schemas import PatientProfile, PredictionResponse
from src.inference.predict import SurvivalPredictor


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at start-up instead of on every request."""
    app.state.predictor = SurvivalPredictor()
    yield


app = FastAPI(
    title="SurvivalAI",
    description="Bayesian clinical survival prediction. Research demonstration only.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health(request: Request) -> dict:
    """Report that the service is running and the model is loaded."""
    return {"status": "ok", "model_version": request.app.state.predictor.config["model_version"]}


@app.get("/model-info")
def model_info(request: Request) -> dict:
    """Describe the model, its inputs, and its test performance."""
    predictor = request.app.state.predictor
    return {**predictor.config, "features": predictor.schema, "metrics": predictor.metrics}


@app.post("/predict", response_model=PredictionResponse)
def predict(patient: PatientProfile, request: Request) -> dict:
    """Predict survival for one patient."""
    return request.app.state.predictor.predict(patient.model_dump())