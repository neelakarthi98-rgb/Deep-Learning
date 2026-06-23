import yfinance as yf
import pandas as pd
import numpy as np
import pickle

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# Download stock data
data = yf.download("AAPL", start="2015-01-01", end="2025-12-31")

close_prices = data[['Close']]

# Scaling
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(close_prices)

# Save scaler
pickle.dump(scaler, open("scaler.pkl", "wb"))

# Create sequences
X = []
y = []

for i in range(60, len(scaled_data)):
    X.append(scaled_data[i-60:i, 0])
    y.append(scaled_data[i, 0])

X = np.array(X)
y = np.array(y)

X = X.reshape(X.shape[0], X.shape[1], 1)

# Build model
model = Sequential()

model.add(LSTM(64, return_sequences=True, input_shape=(60,1)))
model.add(Dropout(0.2))

model.add(LSTM(64))
model.add(Dropout(0.2))

model.add(Dense(25))
model.add(Dense(1))

model.compile(
    optimizer='adam',
    loss='mean_squared_error'
)

# Train
model.fit(
    X,
    y,
    epochs=20,
    batch_size=32
)

# Save model
model.save("stock_model.keras")

print("Model saved successfully")