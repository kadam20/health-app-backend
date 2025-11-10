# src/app.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd
import uvicorn
from fastapi import Request

app = FastAPI()

# Add CORS middleware to allow localhost origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4200"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load("models/xgb_pipeline.joblib")

class HealthData(BaseModel):
    Age: float
    Gender: str
    Glucose: float
    Blood_Pressure: float
    BMI: float
    Oxygen_Saturation: float
    LengthOfStay: float
    Cholesterol: float
    Triglycerides: float
    HbA1c: float
    Smoking: str
    Alcohol: str
    Physical_Activity: str
    Diet_Score: float
    Family_History: str
    Stress_Level: float
    Sleep_Hours: float

@app.get("/")
def welcome():
    return {"message": "Welcome to the Diabetes Prediction API. Use the /predict endpoint to get predictions."}

@app.post("/predict")
def predict(data: HealthData):
    print("Received HealthData:", data)
    df = pd.DataFrame([data.dict()])
    print("DataFrame for prediction:", df)
    # rename if needed to match training columns
    proba = model.predict_proba(df)[:,1][0]
    return {"diabetes_probability": float(proba)}

@app.get("/predict_dummy")
def predict_dummy():
    dummy_data = {
        "Age": 46.0,
        "Gender": "Male",
        "Glucose": 137.04,
        "Blood_Pressure": 135.27,
        "BMI": 28.9,
        "Oxygen_Saturation": 96.04,
        "LengthOfStay": 6.0,
        "Cholesterol": 231.88,
        "Triglycerides": 210.56,
        "HbA1c": 7.61,
        "Smoking": "0",
        "Alcohol": "0",
        "Physical_Activity": "-0.2",
        "Diet_Score": 3.54,
        "Family_History": "0",
        "Stress_Level": 5.07,
        "Sleep_Hours": 6.05,
    }

    df = pd.DataFrame([dummy_data])
    df = df.rename(
        columns={
            "Blood_Pressure": "Blood Pressure",
            "Oxygen_Saturation": "Oxygen Saturation",
            "Physical_Activity": "Physical Activity",
            "Diet_Score": "Diet Score",
            "Family_History": "Family History",
            "Stress_Level": "Stress Level",
            "Sleep_Hours": "Sleep Hours",
        }
    )
    proba = model.predict_proba(df)[:, 1][0]
    return {
        "diabetes_probability": float(proba),
        "note": "Prediction generated from dummy sample input.",
    }


@app.post("/test")
def asd(request: Request):
    data = request.json()
    print("Received HealthData:", data)
    return {"message": "Test endpoint received data."}


if __name__ == "__main__":
    uvicorn.run("src.app:app", host="127.0.0.1", port=8000, reload=True)