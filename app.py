from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Literal
import joblib
import pandas as pd
import numpy as np
import uvicorn
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="🧠 Depression Diagnosis API", 
    description="Professional Screening API using the ML model.",
    version="1.1.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

try:
    artifacts = joblib.load('LatestModel.pkl')
    model = artifacts['model']
    features = artifacts['features']
    labels = artifacts['labels']
    print(f"✅ Model Loaded. Trained to recognize classes: {labels}")
except FileNotFoundError:
    print("❌ Error: 'model_artifacts.pkl' not found. Run your trainer script first!")
    model = None
except Exception as e:
    print(f"❌ Unexpected Error: {e}")
    model = None


class PatientInput(BaseModel):
    mood_score: Literal["Low", "Medium", "High"]
    pleasure: Literal["No", "Maybe", "Yes"]
    body_health: Literal["Poor", "Average", "Good"]
    tiredness: Literal["Low", "Medium", "High"]
    sleep_hours: Literal["Poor", "Average", "Good"]
    appetite_change: Literal["No", "Maybe", "Yes"]
    hopelessness: Literal["Good Hope", "Moderate Hope", "Hopeless"]

@app.get("/")
def read_root():
    return {
        "status": "Online",
        "model_loaded": model is not None,
        "api_docs": "/docs"
    }

@app.post("/predict")
def predict_depression(patient: PatientInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not initialized on the server.")
    
    try:
        # 4. Convert incoming JSON to list
        data = [
            patient.mood_score, 
            patient.pleasure, 
            patient.body_health, 
            patient.tiredness, 
            patient.sleep_hours, 
            patient.appetite_change, 
            patient.hopelessness
        ]
        
        # 5. Define column names (must match the training DataFrame exactly)
        columns = [
            'Mood_Score', 'Pleasure_Yes_No', 'Body_Health', 'Tiredness', 
            'Sleep_Hours', 'Appetite_Change_Yes_No', 'Hopelessness_Yes_No'
        ]
        
        input_df = pd.DataFrame([data], columns=columns)
        
        # 6. One-Hot Encoding & Feature Alignment
        # This creates the 0s and 1s and ensures they are in the exact order the model expects
        X_input = pd.get_dummies(input_df).reindex(columns=features, fill_value=0)
        
        # 7. Generate Prediction and Probabilities
        prediction_idx = int(model.predict(X_input)[0])
        probabilities = model.predict_proba(X_input)[0]
        
        # 8. Map numerical index back to human labels
        diagnosis = labels[prediction_idx]
        
        # Create a dictionary of all class probabilities
        prob_dict = {
            labels[i]: f"{round(float(probabilities[i] * 100), 2)}%" 
            for i in range(len(labels))
        }
        
        return {
            "result": {
                "diagnosis": diagnosis,
                "confidence": f"{round(float(np.max(probabilities) * 100), 2)}%",
                "detailed_probabilities": prob_dict
            },
            "meta": {
                "disclaimer": "This is a research-based screening tool and not a clinical diagnosis."
            }
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction Error: {str(e)}")

# 9. Entry point for running the server
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)