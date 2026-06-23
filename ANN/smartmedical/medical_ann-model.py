import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import joblib

# Load dataset
df = pd.read_csv("patient_data.csv")

# Encode symptoms
encoder = LabelEncoder()
df["Symptoms"] = encoder.fit_transform(df["Symptoms"])

X = df[["BloodPressure","SugarLevel","HeartRate","OxygenLevel","Symptoms"]]
y = df["Disease"]

# Encode target
disease_encoder = LabelEncoder()
y = disease_encoder.fit_transform(y)

# Scale data
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,y,test_size=0.2,random_state=42
)

# ANN Model
model = Sequential()

model.add(Dense(16,activation='relu',input_dim=5))
model.add(Dense(8,activation='relu'))
model.add(Dense(3,activation='softmax'))

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(X_train,y_train,epochs=100)

# Save
model.save("model.h5")
joblib.dump(scaler,"scaler.pkl")
joblib.dump(encoder,"symptom_encoder.pkl")
joblib.dump(disease_encoder,"disease_encoder.pkl")

print("Model Saved Successfully")