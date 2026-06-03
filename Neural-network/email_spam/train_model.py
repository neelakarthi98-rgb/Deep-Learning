import pandas as pd
import pickle
import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Perceptron
from sklearn.metrics import classification_report

nltk.download('punkt')
nltk.download('stopwords')

# Load Dataset
df = pd.read_csv("dataset/spam.csv", encoding='latin1')

df = df[['v1', 'v2']]
df.columns = ['label', 'message']

# Text Cleaning
stop_words = set(stopwords.words('english'))

def clean_text(text):
    tokens = word_tokenize(str(text).lower())
    words = [word for word in tokens if word.isalnum()]
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

df['clean_text'] = df['message'].apply(clean_text)

# TF-IDF
tfidf = TfidfVectorizer(max_features=5000)

X = tfidf.fit_transform(df['clean_text']).toarray()

y = df['label'].map({
    'ham':0,
    'spam':1
})

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Perceptron Classifier
model = Perceptron()

model.fit(X_train, y_train)

pred = model.predict(X_test)

print("\nClassification Report\n")
print(classification_report(y_test, pred))

# Save Model
pickle.dump(model, open("spam_model.pkl", "wb"))
pickle.dump(tfidf, open("tfidf.pkl", "wb"))

print("Model Saved Successfully")