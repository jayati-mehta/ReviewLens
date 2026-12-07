"""Sentiment classification and review analytics."""
from pathlib import Path
from functools import lru_cache
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

DATA = Path(__file__).parent / "data" / "reviews.csv"

def load_data():
    return pd.read_csv(DATA)

@lru_cache(maxsize=1)
def train():
    data=load_data()
    x_train,x_test,y_train,y_test=train_test_split(data.text,data.sentiment,test_size=.25,stratify=data.sentiment,random_state=42)
    model=make_pipeline(TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True),LogisticRegression(max_iter=1000,random_state=42))
    # Keep the evaluation separate from the final fitted model
    model.fit(x_train,y_train)
    predictions=model.predict(x_test)
    report=classification_report(y_test,predictions,output_dict=True,zero_division=0)
    labels=sorted(data.sentiment.unique())
    matrix=confusion_matrix(y_test,predictions,labels=labels)
    model.fit(data.text,data.sentiment)
    return model,report,matrix,labels

def analyze(text):
    if not isinstance(text,str) or not text.strip():
        raise ValueError("Review must contain text")
    model,*_=train()
    probabilities=model.predict_proba([text])[0]
    index=probabilities.argmax()
    return {"sentiment":str(model.classes_[index]),"confidence":float(probabilities[index])}

def keywords(texts, limit=10):
    if not texts:
        return []
    vectorizer=TfidfVectorizer(stop_words="english",ngram_range=(1,2))
    try:
        matrix=vectorizer.fit_transform(texts)
    except ValueError:
        return []
    scores=matrix.mean(axis=0).A1
    terms=vectorizer.get_feature_names_out()
    return [{"term":str(terms[i]),"score":float(scores[i])} for i in scores.argsort()[::-1][:limit]]
