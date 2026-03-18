import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib

def load_data():
    df = pd.read_csv('data/Housing.csv')
    return df

def preprocess_data(df):
    dataset = df.values
    X = dataset[:, :10]
    y = dataset[:, 10]

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    
    joblib.dump(scaler, "models/scaler.pkl")

    return X_scaled, y