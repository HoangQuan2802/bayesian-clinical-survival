"""Streamlit web app for the SurvivalAI prediction API."""

import os

import altair as alt
import pandas as pd
import requests
import streamlit as st

# The app only talks to the API, so the model logic lives in one place.
# The URL is configurable because it will be different inside Docker.
API_URL = os.getenv("API_URL", "http://localhost:8000")

DISEASE_GROUPS = [
    "ARF/MOSF w/Sepsis", "CHF", "COPD", "Cirrhosis",
    "Colon Cancer", "Coma", "Lung Cancer", "MOSF w/Malig",
]

# Made-up example profiles, not real patients: no patient data ships with the app.
PRESETS = {
    "COPD, 65-year-old man": {
        "age": 65, "sex": "male", "dzgroup": "COPD", "num_co": 2,
        "diabetes": True, "dementia": False,
        "meanbp": 80.0, "crea": 1.2, "alb": 3.0, "wblc": 10.5,
    },
    "Coma, 65-year-old man": {
        "age": 65, "sex": "male", "dzgroup": "Coma", "num_co": 2,
        "diabetes": True, "dementia": False,
        "meanbp": 80.0, "crea": 1.2, "alb": 3.0, "wblc": 10.5,
    },
    "Lung cancer, 72-year-old woman": {
        "age": 72, "sex": "female", "dzgroup": "Lung Cancer", "num_co": 1,
        "diabetes": False, "dementia": False,
        "meanbp": 90.0, "crea": 0.9, "alb": 3.2, "wblc": 8.0,
    },
    "Dementia without lab results, 85-year-old woman": {
        "age": 85, "sex": "female", "dzgroup": "CHF", "num_co": 3,
        "diabetes": False, "dementia": True,
        "meanbp": None, "crea": None, "alb": None, "wblc": None,
    },
}


def patient_form() -> dict:
    """Draw the sidebar inputs and return the patient profile."""
    st.sidebar.header("Patient profile")
    preset = st.sidebar.selectbox("Start from an example", list(PRESETS))
    default = PRESETS[preset]

    # Widget keys include the preset name, so choosing another example
    # resets every input to that example's values.
    def key(name: str) -> str:
        return f"{preset}-{name}"

    # The input limits mirror the API validation rules.
    age = st.sidebar.number_input("Age (years)", 18, 120, default["age"], key=key("age"))
    sex = st.sidebar.selectbox(
        "Sex", ["male", "female"],
        index=["male", "female"].index(default["sex"]), key=key("sex"),
    )
    dzgroup = st.sidebar.selectbox(
        "Disease group", DISEASE_GROUPS,
        index=DISEASE_GROUPS.index(default["dzgroup"]), key=key("dzgroup"),
    )
    num_co = st.sidebar.number_input(
        "Number of comorbidities", 0, 15, default["num_co"], key=key("num_co")
    )
    diabetes = st.sidebar.checkbox("Diabetes", default["diabetes"], key=key("diabetes"))
    dementia = st.sidebar.checkbox("Dementia", default["dementia"], key=key("dementia"))

    # An empty box is sent as null, and the model imputes the value.
    st.sidebar.subheader("Day-3 measurements")
    st.sidebar.caption("Leave a box empty if the value was not measured.")
    meanbp = st.sidebar.number_input(
        "Mean blood pressure (mmHg)", 1.0, 300.0, default["meanbp"], key=key("meanbp")
    )
    crea = st.sidebar.number_input(
        "Serum creatinine (mg/dL)", 0.1, 30.0, default["crea"], key=key("crea")
    )
    alb = st.sidebar.number_input(
        "Serum albumin (g/dL)", 0.1, 7.0, default["alb"], key=key("alb")
    )
    wblc = st.sidebar.number_input(
        "White blood cells (thousands)", 0.0, 300.0, default["wblc"], key=key("wblc")
    )

    return {
        "age": age, "sex": sex, "dzgroup": dzgroup, "num_co": num_co,
        "diabetes": diabetes, "dementia": dementia,
        "meanbp": meanbp, "crea": crea, "alb": alb, "wblc": wblc,
    }


def fetch_prediction(patient: dict) -> dict:
    """Send the patient profile to the API and return its answer."""
    response = requests.post(f"{API_URL}/predict", json=patient, timeout=10)
    response.raise_for_status()
    return response.json()


def survival_chart(curve: dict) -> alt.LayerChart:
    """Plot the mean survival curve with its 95% credible band."""
    base = alt.Chart(pd.DataFrame(curve)).encode(
        x=alt.X("days:Q", title="Days after study day 3")
    )
    # The y-axis is fixed at 0-100% so different patients can be compared fairly.
    band = base.mark_area(opacity=0.25).encode(
        y=alt.Y(
            "lower:Q",
            title="Survival probability",
            scale=alt.Scale(domain=[0, 1]),
            axis=alt.Axis(format="%"),
        ),
        y2="upper:Q",
    )
    line = base.mark_line().encode(
        y="mean:Q",
        tooltip=[
            alt.Tooltip("days:Q", title="Day"),
            alt.Tooltip("mean:Q", title="Survival", format=".1%"),
            alt.Tooltip("lower:Q", title="Lower 95%", format=".1%"),
            alt.Tooltip("upper:Q", title="Upper 95%", format=".1%"),
        ],
    )
    return band + line


def main() -> None:
    st.set_page_config(page_title="Patient Survival Curve", layout="wide")
    st.title("Patient Survival Curve")
    st.caption(
        "Bayesian survival prediction for seriously ill hospitalized adults. "
        "Research demonstration only, not for clinical decisions."
    )

    patient = patient_form()

    try:
        result = fetch_prediction(patient)
    except requests.ConnectionError:
        st.error(f"Cannot reach the API at {API_URL}. Is the FastAPI server running?")
        st.stop()
    except requests.RequestException as error:
        st.error(f"The API request failed: {error}")
        st.stop()

    # Warnings come first so the user reads them before trusting the numbers.
    for message in result["warnings"]:
        st.warning(message)

    columns = st.columns(len(result["predictions"]))
    for column, item in zip(columns, result["predictions"]):
        low, high = item["credible_interval_95"]
        column.metric(f"{item['day']}-day survival", f"{item['survival_probability']:.0%}")
        column.caption(f"95% credible interval: {low:.0%} to {high:.0%}")

    st.subheader("Predicted survival curve")
    st.altair_chart(survival_chart(result["curve"]))
    # Users may read the band as total uncertainty, which it is not.
    st.caption(
        "The shaded band shows uncertainty about the model parameters. "
        "It does not cover errors caused by the model's own assumptions."
    )

    st.divider()
    st.caption(f"{result['model_type']}, version {result['model_version']}")


if __name__ == "__main__":
    main()