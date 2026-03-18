import numpy as np
import joblib
from tensorflow.keras.models import load_model

model = load_model("models/model_v1.keras")
scaler = joblib.load("models/scaler.pkl")

def predict(input_data):
    input_array = np.array(input_data).reshape(1, -1)

    
    input_scaled = scaler.transform(input_array)

    pred = model.predict(input_scaled)

    return float(pred[0][0])