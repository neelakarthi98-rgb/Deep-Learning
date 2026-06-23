import pandas as pd
import numpy as np
import pickle
import nltk
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout

nltk.download('stopwords')
nltk.download('wordnet')

# Load dataset
data = pd.read_csv("imdb_dataset.csv")
print(data.info())

# Remove rows with missing values
data.dropna(inplace=True)

# Convert review column to string
data['review'] = data['review'].astype(str)

print(data.isnull().sum())

# Encode labels
data['sentiment'] = data['sentiment'].map({
    'positive':1,
    'negative':0
})

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()


def preprocess(text):

    # Convert to string
    text = str(text)

    # Remove special characters
    text = re.sub(r'[^a-zA-Z]', ' ', text)

    # Convert to lowercase and tokenize
    words = text.lower().split()

    # Remove stopwords
    words = [w for w in words if w not in stop_words]

    # Lemmatization
    words = [lemmatizer.lemmatize(w) for w in words]

    return " ".join(words)


data['review'] = data['review'].apply(preprocess)

# Tokenization
tokenizer = Tokenizer(num_words=5000)
tokenizer.fit_on_texts(data['review'])

X = tokenizer.texts_to_sequences(data['review'])
X = pad_sequences(X, maxlen=100)

y = data['sentiment']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Model
model = Sequential()

model.add(Embedding(10000,128,input_length=200))

model.add(LSTM(128, return_sequences=True))
model.add(Dropout(0.3))

model.add(LSTM(64))
model.add(Dropout(0.3))

model.add(Dense(32, activation='relu'))

model.add(Dense(1, activation='sigmoid'))

model.compile(
    loss='binary_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=32,
    validation_data=(X_test,y_test)
)

# Save model
model.save("sentiment_model.h5")

with open("tokenizer.pkl","wb") as f:
    pickle.dump(tokenizer,f)

print("Model saved successfully!")