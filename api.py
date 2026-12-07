from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from model import analyze, keywords

app=FastAPI(title="ReviewLens",version="1.0.0")

class Review(BaseModel):
    text: str=Field(min_length=1,max_length=5000)

class Batch(BaseModel):
    reviews: list[Review]=Field(min_length=1,max_length=100)

@app.get("/health")
def health():
    return {"status":"ok"}

@app.post("/predict")
def predict(review: Review):
    try:
        return analyze(review.text)
    except ValueError as exc:
        raise HTTPException(status_code=422,detail=str(exc)) from exc

@app.post("/batch")
def batch(payload: Batch):
    results=[predict(review) for review in payload.reviews]
    return {"results":results,"keywords":keywords([r.text for r in payload.reviews])}
