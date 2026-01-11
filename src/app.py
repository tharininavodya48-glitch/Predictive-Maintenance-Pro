from fastapi import FastAPI
import joblib
import numpy as np
from typing import List

# 1. Initialize the FastAPI app
app = FastAPI(title="Engine Predictive Maintenance API")

# 2. Load the trained model and scaler
# Professional Tip: We load these once when the app starts
model = joblib.load('models/maintenance_model.joblib')
scaler = joblib.load('models/scaler.joblib')

@app.get("/")
def home():
    return {"message": "Predictive Maintenance API is Running"}

@app.post("/predict")
def predict(sensor_input: List[float]):
    """
    Accepts a list of sensor values and returns the Predicted RUL.
    Expected input: 31 features (3 settings + 14 raw sensors + 14 rolling means).
    """
    try:
        # 1. Check if the input length is correct
        if len(sensor_input) != 31:
            return {
                "status": "error", 
                "message": f"Shape mismatch. Expected 31 features, but you provided {len(sensor_input)}."
            }

        # 2. Convert input to a 2D array for the model
        data = np.array(sensor_input).reshape(1, -1)
        
        # 3. SCALE the data (Professional Requirement)
        # The model was trained on data between 0 and 1. We must transform the input too.
        data_scaled = scaler.transform(data)
        
        # 4. Make prediction using the scaled data
        prediction = model.predict(data_scaled)
        
        return {
            "status": "success",
            "predicted_remaining_useful_life": round(float(prediction[0]), 2),
            "unit": "cycles"
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)