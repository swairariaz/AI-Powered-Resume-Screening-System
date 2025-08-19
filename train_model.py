import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import cross_val_predict
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import joblib
from extract_text import preprocess_text

# Load dataset
df = pd.read_csv('data/resume_dataset.csv')

# Check categories
print("Categories in dataset:", df['category'].unique())

# Preprocess all texts
df['processed_text'] = df['text'].apply(lambda x: preprocess_text(x)['full_text'])

# Vectorize
vectorizer = TfidfVectorizer(max_features=500)
X = vectorizer.fit_transform(df['processed_text'])
y = df['category']

# Train with cross-validation
model = MultinomialNB()
predictions = cross_val_predict(model, X, y, cv=3)  # 3-fold cross-validation
print("Cross-validated Accuracy:", accuracy_score(y, predictions))

# Train final model on full dataset
model.fit(X, y)

# Save model and vectorizer
joblib.dump(model, 'models/classifier_model.pkl')
joblib.dump(vectorizer, 'models/vectorizer.pkl')