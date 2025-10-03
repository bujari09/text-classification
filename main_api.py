from fastapi import FastAPI
from pydantic import BaseModel
from preprocess import clean_text
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
import joblib
import numpy as np
import os

os.makedirs("models", exist_ok=True)

dataset = load_dataset("ag_news")
train_data = dataset["train"]
test_data = dataset["test"]

import pandas as pd
train_df = pd.DataFrame(train_data)
test_df = pd.DataFrame(test_data)

from tqdm import tqdm
tqdm.pandas()
train_df['clean_text'] = train_df['text'].progress_apply(clean_text)
test_df['clean_text']  = test_df['text'].progress_apply(clean_text)

vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1,2), stop_words='english')
X_train = vectorizer.fit_transform(train_df['clean_text'])
X_test  = vectorizer.transform(test_df['clean_text'])

y_train = train_df['label']
y_test  = test_df['label']

lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)

nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)

joblib.dump(lr_model, "models/logreg_model.joblib")
joblib.dump(nb_model, "models/nb_model.joblib")
joblib.dump(vectorizer, "models/tfidf_vectorizer.joblib")

label_map = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}

app = FastAPI(title="Text Classification API")

class TextItem(BaseModel):
    text: str

def predict_models(text: str):
    ct = clean_text(text)
    v = vectorizer.transform([ct])

    if v.sum() == 0:
        warning = "Input text contains no known words. Prediction may be unreliable."
    else:
        warning = None

    probs_lr = lr_model.predict_proba(v)[0]
    probs_nb = nb_model.predict_proba(v)[0]

    lr_pred = label_map[np.argmax(probs_lr)]
    nb_pred = label_map[np.argmax(probs_nb)]

    return {
        "warning": warning,
        "LogisticRegression": {label_map[i]: float(probs_lr[i]) for i in range(len(probs_lr))},
        "LR_Prediction": lr_pred,
        "NaiveBayes": {label_map[i]: float(probs_nb[i]) for i in range(len(probs_nb))},
        "NB_Prediction": nb_pred
    }

@app.post("/predict")
def predict(item: TextItem):
    return predict_models(item.text)

@app.get("/")
def read_root():
    return {"message": "Welcome to the Text Classification API. Use POST /predict with {'text': 'your sentence'}"}
