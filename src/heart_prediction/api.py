import pickle
from fastapi import FastAPI
import structlog

from heart_prediction import config
from heart_prediction.schemas import Patient, PredictionResponse

log = structlog.get_logger()
app = FastAPI(title="Heart Disease Prediction API")

with open(config.MODEL_PATH, "rb") as f_in:
    model = pickle.load(f_in)


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict", response_model=PredictionResponse)
def predict(patient: Patient):
    patient_dict = patient.model_dump()
    for k, v in patient_dict.items():
        if isinstance(v, str):
            patient_dict[k] = v.lower()

    prob = float(model.predict_proba([patient_dict])[0, 1])
    decision = prob >= config.THRESHOLD

    log.info("prediction_made", probability=round(prob, 4), decision=decision)
    return PredictionResponse(
        heart_disease_probability=round(prob, 4),
        has_heart_disease=decision,
    )
