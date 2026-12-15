# Heart Disease Prediction (End-to-End MLOps Project)

Complete 5-section MLOps project predicting heart disease (`HeartDisease`) using `heart.csv`, training and comparing **3 distinct models** (`LogisticRegression`, `RandomForestClassifier`, `GradientBoostingClassifier`).

## Project Structure
- `notebooks/exploration.ipynb`: Data cleaning, feature importance, One-Hot Encoding, training 3 models, Confusion Matrix & saving baseline (Sections 1 & 2).
- `src/heart_prediction/`: Modular Python package with Pydantic validation, structured logging (`structlog`), MLflow tracking/registry, and FastAPI (Sections 3 & 4).
- `Dockerfile`: Containerized API service (Section 5).

## How to Run
1. Install dependencies:
   ```bash
   uv sync
   ```
2. Train all 3 models, register champion & export:
   ```bash
   uv run train
   uv run register
   uv run export
   ```
3. Run API locally:
   ```bash
   uv run fastapi dev src/heart_prediction/api.py
   ```
4. Run with Docker:
   ```bash
   docker build -t heart-api .
   docker run -d --rm --name heart -p 8000:8000 heart-api
   ```
