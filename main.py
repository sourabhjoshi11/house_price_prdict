from fastapi import FastAPI
from pydantic import BaseModel
from predict import predict
app = FastAPI()

class InputData(BaseModel):
    features: list

@app.post("/predict")
def predictt(data: InputData):
    result = predict(data.features)
    return {"prediction": result}