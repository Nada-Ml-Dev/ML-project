# Heart Disease Prediction (End-to-End MLOps Project)

Complete Machine Learning & MLOps pipeline predicting heart disease (`HeartDisease`) using `heart.csv`, training and comparing **3 distinct models** (`LogisticRegression`, `RandomForestClassifier`, `GradientBoostingClassifier`).

## Project Structure

```text
ml-project/
├── data/
│   └── heart.csv                     # Clinical dataset (918 records, 11 features + target)
├── model/
│   └── model.bin                     # Exported champion Scikit-Learn pipeline artifact
├── notebooks/
│   └── exploration.ipynb             # EDA, mutual information/correlation analysis, confusion matrix
├── src/
│   └── heart_prediction/
│       ├── config.py                 # Centralized paths, feature lists, threshold (0.4), MLflow URI
│       ├── train.py                  # Data cleaning, 3-model training, MLflow experiment logging
│       ├── register.py               # Champion selection & @champion alias assignment in registry
│       ├── export.py                 # Exports @champion model to model/model.bin
│       ├── schemas.py                # Pydantic input range validation & response schemas
│       └── api.py                    # FastAPI app (/health, /predict) with structlog observability
├── Dockerfile                        # Containerized FastAPI inference service
├── pyproject.toml                    # Project dependencies & uv script entry points
└── uv.lock                           # Locked dependency graph
```



## Architecture & Workflow

```text
data/heart.csv
      │
      ▼
[ train.py ] ──► Cleans data, fits DictVectorizer + Classifier pipelines, logs runs to MLflow (SQLite)
      │
      ▼
[ register.py ] ──► Selects top validation accuracy run, registers to MLflow Model Registry as @champion
      │
      ▼
[ export.py ] ──► Loads models:/heart-model@champion and exports standalone model/model.bin
      │
      ▼
[ api.py ] ──► FastAPI service loads model.bin at startup, validates via Pydantic, serves /predict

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
