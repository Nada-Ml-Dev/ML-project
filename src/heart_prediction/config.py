from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT_DIR / "data" / "heart.csv"
MODEL_DIR = ROOT_DIR / "model"
MODEL_PATH = MODEL_DIR / "model.bin"

TARGET = "heartdisease"
NUMERICAL = ["age", "restingbp", "cholesterol", "maxhr", "oldpeak"]
CATEGORICAL = [
    "sex",
    "chestpaintype",
    "fastingbs",
    "restingecg",
    "exerciseangina",
    "st_slope",
]

RANDOM_STATE = 42
TEST_SIZE = 0.2
THRESHOLD = 0.4
MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "heart-disease-experiment"
MODEL_NAME = "heart-model"
