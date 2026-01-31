# Twitter Sentiment Analysis API (BERT Fine-Tuning)

This project fine-tunes a Transformer (BERT-like) model for sentiment analysis and serves it via a FastAPI REST API, plus a simple Streamlit UI. Everything is containerized with Docker and orchestrated with `docker-compose.yml`.

## Folder structure

```
.
├── data/
│   ├── raw/
│   └── processed/
├── model_output/
├── results/
├── scripts/
│   ├── preprocess.py
│   ├── train.py
│   └── batch_predict.py
├── src/
│   ├── api.py
│   └── ui.py
├── tests/
├── Dockerfile.api
├── Dockerfile.ui
├── docker-compose.yml
├── .env.example
└── README.md
```

## Requirements

- Python 3.10+ (for local scripts)
- Docker + Docker Compose (for containerized API/UI)

## Setup (local)

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Step 1: Preprocess data

This downloads the IMDb dataset from Hugging Face Datasets and writes:
- `data/processed/train.csv`
- `data/processed/test.csv`

Run:

```bash
python scripts/preprocess.py
```

Optional (for faster iterations):

```bash
python scripts/preprocess.py --max-train-samples 2000 --max-test-samples 1000
```

## Step 2: Train / fine-tune model

This:
- loads `data/processed/train.csv` and `data/processed/test.csv`
- fine-tunes a BERT-like model (default: DistilBERT for speed)
- writes required metrics to `results/metrics.json`
- writes run summary to `results/run_summary.json`
- saves artifacts to `model_output/` for the API

Run:

```bash
python scripts/train.py
```

You can override defaults:

```bash
python scripts/train.py --model-name distilbert-base-uncased --batch-size 8 --num-epochs 1 --learning-rate 2e-5
```

## Step 3: Run API + UI with Docker

After training (so `model_output/` exists), build and run:

```bash
docker compose up --build -d
```

Verify health:

```bash
curl http://localhost:8000/health
```

Expected response:

```json
{"status":"ok"}
```

## API usage

### Health check

`GET /health`

```bash
curl http://localhost:8000/health
```

### Predict sentiment

`POST /predict`

Request:

```bash
curl -X POST http://localhost:8000/predict ^
  -H "Content-Type: application/json" ^
  -d "{\"text\":\"I love this product!\"}"
```

Response:

```json
{
  "sentiment": "positive",
  "confidence": 0.97
}
```

## UI usage

Open the Streamlit UI after `docker compose up`:

- UI: `http://localhost:8501`

## Batch prediction

Input CSV must contain a `text` column.

Example:

```bash
python scripts/batch_predict.py --input-file data/unseen/predict_data.csv --output-file results/predictions.csv
```

Output adds:
- `predicted_sentiment`
- `confidence`

## Notes on large files

- `model_output/` and `results/` are commonly large and are gitignored by default here.
- To regenerate them, run:
  - `python scripts/preprocess.py`
  - `python scripts/train.py`

