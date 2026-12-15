from typing import Literal
from pydantic import BaseModel, Field


class Patient(BaseModel):
    age: int = Field(..., ge=1, le=120)
    sex: Literal["M", "F"]
    chestpaintype: Literal["ATA", "NAP", "ASY", "TA"]
    restingbp: int = Field(..., ge=50, le=250)
    cholesterol: int = Field(..., ge=0, le=700)
    fastingbs: Literal[0, 1]
    restingecg: Literal["Normal", "ST", "LVH"]
    maxhr: int = Field(..., ge=50, le=230)
    exerciseangina: Literal["Y", "N"]
    oldpeak: float = Field(..., ge=-5.0, le=10.0)
    st_slope: Literal["Up", "Flat", "Down"]


class PredictionResponse(BaseModel):
    heart_disease_probability: float
    has_heart_disease: bool
