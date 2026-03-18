from preprocess import load_data, preprocess_data
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import joblib

df = load_data()
X, y = preprocess_data(df)


X_train, X_test_and_val, y_train, y_test_and_val = train_test_split(
    X, y, test_size=0.30, random_state=42
)

X_test, X_val, y_test, y_val = train_test_split(
    X_test_and_val, y_test_and_val, test_size=0.50, random_state=42
)

model = Sequential([
    Dense(32, activation='relu', input_shape=(10,)),
    Dense(32, activation='relu'),
    Dense(1, activation='sigmoid'),
])

model.compile(
    optimizer='sgd',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.fit(X_train, y_train, epochs=100, batch_size=32,
          validation_data=(X_val, y_val))


model.save("models/model_v1.keras")

print("Test Accuracy:", model.evaluate(X_test, y_test)[1])