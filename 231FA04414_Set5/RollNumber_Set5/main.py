from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
from pathlib import Path

app = FastAPI(title="Crop Recommendation API", version="1.0")
MODEL_PATH = Path(__file__).with_name("best_crop_model.pkl")
model = joblib.load(MODEL_PATH)

class CropInput(BaseModel):
    nitrogen: float
    phosphorus: float
    potassium: float
    temperature_c: float
    rainfall_mm: float
    soil_ph: float
    humidity_pct: float

@app.get("/")
def home():
    return {"message": "Crop Recommendation API is running"}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict")
def predict(data: CropInput):
    input_df = pd.DataFrame([data.model_dump()])
    prediction = model.predict(input_df)
    return {"recommended_crop": str(prediction[0])}
