from fastapi.testclient import TestClient
from api import app
from model import analyze, train, keywords
import pytest

client=TestClient(app)

def test_model():
    result=analyze("Excellent quality")
    assert result["sentiment"] in {"positive","negative","neutral"}
    assert 0<=result["confidence"]<=1
    assert train()[2].sum()==12

def test_empty():
    with pytest.raises(ValueError):
        analyze(" ")
    assert keywords([])==[]

def test_api():
    assert client.get("/health").json()=={"status":"ok"}
    assert client.post("/predict",json={"text":"Great quality"}).status_code==200
    assert client.post("/predict",json={"text":" "}).status_code==422
    assert client.post("/batch",json={"reviews":[{"text":"Good"},{"text":"Bad"}]}).status_code==200
    assert client.post("/batch",json={"reviews":[]}).status_code==422
