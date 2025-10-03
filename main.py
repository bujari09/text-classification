from datasets import load_dataset
from preprocess import clean_text
from tqdm import tqdm
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

os.makedirs("models", exist_ok=True)


dataset = load_dataset("ag_news")
train_data = dataset["train"]
test_data  = dataset["test"]

train_df = pd.DataFrame(train_data)
test_df  = pd.DataFrame(test_data)

tqdm.pandas()
train_df['clean_text'] = train_df['text'].progress_apply(clean_text)
test_df['clean_text']  = test_df['text'].progress_apply(clean_text)

#TF-IDF
vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words='english')
X_train = vectorizer.fit_transform(train_df['clean_text'])
X_test  = vectorizer.transform(test_df['clean_text'])

y_train = train_df['label']
y_test  = test_df['label']

#Logistic Regression
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)

#Naive Bayes
nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)

y_pred_lr = lr_model.predict(X_test)
y_pred_nb = nb_model.predict(X_test)

print("=== Logistic Regression ===")
print("Accuracy:", accuracy_score(y_test, y_pred_lr))
print(classification_report(y_test, y_pred_lr))

print("=== Naive Bayes ===")
print("Accuracy:", accuracy_score(y_test, y_pred_nb))
print(classification_report(y_test, y_pred_nb))

# 8️⃣ Confusion matrix for Logistic Regression
cm = confusion_matrix(y_test, y_pred_lr)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=dataset['train'].features['label'].names,
            yticklabels=dataset['train'].features['label'].names)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix - Logistic Regression")
plt.show()

joblib.dump(lr_model, "models/logreg_model.joblib")
joblib.dump(nb_model, "models/nb_model.joblib")
joblib.dump(vectorizer, "models/tfidf_vectorizer.joblib")

label_map = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}

def predict_text(text):
    ct = clean_text(text)
    v = vectorizer.transform([ct])

    if v.sum() == 0:
        print("⚠️ Warning: Input text contains no known words. Prediction may be unreliable.")

    probs_lr = lr_model.predict_proba(v)[0]
    print("=== Logistic Regression Prediction ===")
    for idx, p in enumerate(probs_lr):
        print(f"{label_map[idx]}: {p * 100:.2f}%")
    pred_lr = label_map[np.argmax(probs_lr)]
    print("Predicted category:", pred_lr)
    print("-" * 20)

    probs_nb = nb_model.predict_proba(v)[0]
    print("=== Naive Bayes Prediction ===")
    for idx, p in enumerate(probs_nb):
        print(f"{label_map[idx]}: {p * 100:.2f}%")
    pred_nb = label_map[np.argmax(probs_nb)]
    print("Predicted category:", pred_nb)
    print("-" * 40)

if __name__ == "__main__":
    print("=== Text Classification CLI ===")
    print("Type a sentence to classify, or 'exit' to quit.\n")
    while True:
        s = input("Enter a sentence or 'exit': ")
        if s.lower() == 'exit':
            break
        predict_text(s)
