# train_model.py
import pandas as pd
import string
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 1. Load the dataset
data = pd.read_csv("dataset/spam.csv", encoding='latin-1')[['v1', 'v2']]
data.columns = ['label', 'message']

# 2. Convert labels to binary values
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

# 3. Clean text (basic)
def clean_text(text):
    text = text.lower()
    text = ''.join([char for char in text if char not in string.punctuation])
    return text

data['message'] = data['message'].apply(clean_text)

# 4. Feature extraction using TF-IDF
vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(data['message'])
y = data['label']

# 5. Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6. Train logistic regression model
model = LogisticRegression()
model.fit(X_train, y_train)

# 7. Evaluate model
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# 8. Save model and vectorizer
import os
os.makedirs("model", exist_ok=True)

with open("model/spam_classifier.pkl", "wb") as model_file:
    pickle.dump(model, model_file)

with open("model/tfidf_vectorizer.pkl", "wb") as vec_file:
    pickle.dump(vectorizer, vec_file)

print("✅ Model and vectorizer saved to 'model/' folder.")