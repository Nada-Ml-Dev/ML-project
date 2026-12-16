import pickle
import mlflow.sklearn
import structlog

from heart_prediction import config

log = structlog.get_logger()


def export_model():
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    model_uri = f"models:/{config.MODEL_NAME}@champion"
    model = mlflow.sklearn.load_model(model_uri)

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.MODEL_PATH, "wb") as f_out:
        pickle.dump(model, f_out)

    log.info("model_exported", path=str(config.MODEL_PATH))


if __name__ == "__main__":
    export_model()
