import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import joblib

# Load dataset
df = pd.read_csv("employee_attrition.csv")

# Encode categorical columns
le_overtime = LabelEncoder()
le_department = LabelEncoder()
le_attrition = LabelEncoder()

df['OverTime'] = le_overtime.fit_transform(df['OverTime'])
df['Department'] = le_department.fit_transform(df['Department'])
df['Attrition'] = le_attrition.fit_transform(df['Attrition'])

# Features and target
X = df.drop("Attrition", axis=1)
y = df["Attrition"]

# Scale data
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# ANN Model
model = Sequential()

model.add(Dense(32, activation='relu', input_shape=(X_train.shape[1],)))
model.add(Dense(16, activation='relu'))
model.add(Dense(1, activation='sigmoid'))

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=8
)

# Save model
model.save("attrition_model.keras")

# Save scaler and encoders
joblib.dump(scaler, "scaler.pkl")
joblib.dump((le_overtime, le_department), "label_encoder.pkl")

print("Model saved successfully.")