import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import pickle

# Load data
df = pd.read_csv("ecommerce_data.csv")

X = df[['Search_Count','Purchase_Count','Cart_Items','Click_Count']]
y = df['Recommended_Product']

# Train model
model = DecisionTreeClassifier()
model.fit(X, y)

# Save model
pickle.dump(model, open("model.pkl", "wb"))

print("Model Trained Successfully!")