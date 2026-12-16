import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import structlog
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from heart_prediction import config

log = structlog.get_logger()


def load_and_clean_data() -> pd.DataFrame:
    df = pd.read_csv(config.DATA_PATH)
    df.columns = df.columns.str.lower().str.replace(" ", "_")

    for col in ["cholesterol", "restingbp"]:
        df[col] = df[col].replace(0, np.nan)
        df[col] = df[col].fillna(df[col].median())

    for col in config.CATEGORICAL:
        if df[col].dtype == "object":
            df[col] = df[col].str.lower()

    return df


def train():
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.EXPERIMENT_NAME)

    df = load_and_clean_data()
    df_train, df_val = train_test_split(
        df, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )

    y_train = df_train[config.TARGET].values
    y_val = df_val[config.TARGET].values

    features = config.CATEGORICAL + config.NUMERICAL
    train_dicts = df_train[features].to_dict(orient="records")
    val_dicts = df_val[features].to_dict(orient="records")

    models = [
        ("logistic_regression", {"C": 1.0}, LogisticRegression(C=1.0, solver="liblinear")),
        ("random_forest", {"max_depth": 5, "n_estimators": 100}, RandomForestClassifier(max_depth=5, n_estimators=100, random_state=42)),
        ("gradient_boosting", {"learning_rate": 0.1, "max_depth": 3}, GradientBoostingClassifier(learning_rate=0.1, max_depth=3, random_state=42)),
    ]

    for model_type, params, clf in models:
        with mlflow.start_run():
            mlflow.log_param("model", model_type)
            mlflow.log_params(params)

            pipeline = make_pipeline(DictVectorizer(sparse=False), clf)
            pipeline.fit(train_dicts, y_train)

            y_pred = pipeline.predict_proba(val_dicts)[:, 1]
            acc = accuracy_score(y_val, y_pred >= config.THRESHOLD)

            mlflow.log_metric("accuracy", acc)
            mlflow.sklearn.log_model(pipeline, artifact_path="model")
            log.info("run_finished", model=model_type, params=params, accuracy=round(acc, 4))


if __name__ == "__main__":
    train()
