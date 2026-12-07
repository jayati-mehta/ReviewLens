# ReviewLens

An NLP customer review analytics application with a REST API and interactive dashboard.

## Features
- Three class sentiment classification using TF-IDF and logistic regression
- Individual and batch predictions through FastAPI
- Negative review keyword ranking, sentiment distribution and CSV export
- Stratified holdout evaluation with precision, recall, F1 and confusion matrix
- Automated unit and API tests

## Quick start
```bash
python -m pip install -r requirements.txt
uvicorn api:app --reload
```
Open http://localhost:8000/docs for interactive API documentation.

In another terminal:
```bash
streamlit run app.py
python -m pytest -q
```

## Example
```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"text":"Excellent quality and quick delivery"}'
```

## Data and limitations
The included 48 hand written fictional reviews are balanced across positive, negative and neutral labels. They are a small demonstration dataset, not genuine Amazon reviews. Metrics are computed on a stratified 25% holdout before refitting on all rows. Results do not establish real world accuracy. Confidence is an uncalibrated model probability. Keyword rankings are descriptive and not formal topic models. Production use would require larger licensed datasets, duplicate control, external validation, privacy protections and monitoring.

## Architecture
- model.py: training and text analysis
- api.py: REST endpoints and request validation
- app.py: interactive dashboard with CSV uploads
- data/reviews.csv: synthetic demo reviews
- test_model.py: regression and API tests

## Docker
```bash
docker build -t reviewlens .
docker run --rm -p 8000:8000 reviewlens
```
The container serves the API. Run the dashboard separately using Streamlit.
