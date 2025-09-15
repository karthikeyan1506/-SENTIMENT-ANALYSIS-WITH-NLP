# ===============================
# SENTIMENT ANALYSIS WITH NLP
# Using TF-IDF and Logistic Regression
# ===============================

# Step 1: Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Step 2: Load Dataset
# Sample dataset: IMDB movie reviews from sklearn
from sklearn.datasets import load_files
import nltk
nltk.download('stopwords')

# If you have your own dataset, replace this section with:
# df = pd.read_csv("your_file.csv")

# For demo, let's use sklearn movie_reviews dataset
from sklearn.datasets import fetch_20newsgroups
categories = ['rec.autos', 'rec.sport.baseball']
data = fetch_20newsgroups(subset='train', categories=categories, shuffle=True, random_state=42)

# Convert dataset into DataFrame
df = pd.DataFrame({'review': data.data, 'label': data.target})

# Map numeric labels to text (0 = autos, 1 = baseball)
df['label'] = df['label'].map({0: 'negative', 1: 'positive'})

print(df.head())

# Step 3: Preprocessing
# For simplicity, TF-IDF handles most cleaning, but we lowercase text
df['review'] = df['review'].str.lower()

# Step 4: Split Data
X_train, X_test, y_train, y_test = train_test_split(df['review'], df['label'], test_size=0.2, random_state=42)

# Step 5: TF-IDF Vectorization
vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Step 6: Build Logistic Regression Model
model = LogisticRegression(max_iter=200)
model.fit(X_train_tfidf, y_train)

# Step 7: Predictions
y_pred = model.predict(X_test_tfidf)

# Step 8: Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Negative','Positive'], yticklabels=['Negative','Positive'])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()
