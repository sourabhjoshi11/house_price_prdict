from preprocess import load_data, preprocess_data
from tensorflow.keras.models import load_model
import joblib
model = load_model("models/model_v1.keras")
def retrain():
    df = load_data()
    X, y = preprocess_data(df)
    
    model.fit(X, y)
    
    joblib.dump(model, "models/model_v2.pkl")

    