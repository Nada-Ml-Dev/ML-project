import mlflow
from mlflow.tracking import MlflowClient
import structlog

from heart_prediction import config

log = structlog.get_logger()


def register_champion():
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    client = MlflowClient()

    experiment = client.get_experiment_by_name(config.EXPERIMENT_NAME)
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["metrics.accuracy DESC"],
        max_results=1,
    )

    best_run = runs[0]
    run_id = best_run.info.run_id
    best_acc = best_run.data.metrics["accuracy"]

    model_uri = f"runs:/{run_id}/model"
    mv = mlflow.register_model(model_uri=model_uri, name=config.MODEL_NAME)
    client.set_registered_model_alias(
        name=config.MODEL_NAME, alias="champion", version=mv.version
    )
    log.info("champion_registered", version=mv.version, accuracy=round(best_acc, 4))


if __name__ == "__main__":
    register_champion()
