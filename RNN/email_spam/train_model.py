import pandas as pd
import numpy as np
import pickle
import re
import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense

# Load dataset
data = pd.read_csv("spam.csv", encoding='utf-8-sig')
print(data.columns)
print(data.head())

data = data[['v1','v2']]
data.columns = ['label','message']

# Convert labels
data['label'] = data['label'].map({'ham':0,'spam':1})

stop_words = set(stopwords.words('english'))

# Preprocessing function
def preprocess(text):

    text = text.lower()
    text = re.sub('[^a-zA-Z]',' ',text)

    words = word_tokenize(text)

    words = [word for word in words if word not in stop_words]

    return " ".join(words)

data['clean_text'] = data['message'].apply(preprocess)

# Tokenizer
tokenizer = Tokenizer(num_words=5000)
tokenizer.fit_on_texts(data['clean_text'])

X = tokenizer.texts_to_sequences(data['clean_text'])
X = pad_sequences(X, maxlen=100)

y = data['label']

X_train,X_test,y_train,y_test = train_test_split(
    X,y,test_size=0.2,random_state=42)

# LSTM Model
model = Sequential()

model.add(Embedding(5000,64,input_length=100))
model.add(LSTM(64))
model.add(Dense(32,activation='relu'))
model.add(Dense(1,activation='sigmoid'))

model.compile(loss='binary_crossentropy',
              optimizer='adam',
              metrics=['accuracy'])

model.fit(X_train,y_train,
          epochs=10,
          batch_size=32,
          validation_data=(X_test,y_test))

# Save model
model.save("spam_model.h5")

with open("tokenizer.pkl","wb") as file:
    pickle.dump(tokenizer,file)

print("Model Saved Successfully")