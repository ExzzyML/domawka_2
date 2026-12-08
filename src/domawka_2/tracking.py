import tempfile
from pathlib import Path

import joblib
import mlflow
import mlflow.catboost
import mlflow.sklearn

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "home-credit-default-risk"


def setup_mlflow():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)


def log_run(run_name, model, flavor, params, valid_auc, fit_seconds,
            extra_metrics=None, tags=None, files=None, preprocessor=None):
    """Один запуск = один эксперимент: параметры, метрики, файлы, препроцессор и модель."""
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params)
        mlflow.log_metric("valid_roc_auc", valid_auc)
        mlflow.log_metric("fit_seconds", fit_seconds)
        for name, value in (extra_metrics or {}).items():
            mlflow.log_metric(name, value)
        if tags:
            mlflow.set_tags(tags)
        for path in files or []:
            mlflow.log_artifact(str(path))

        if preprocessor is not None:
            # препроцессор нужен, чтобы модель принимала данные в исходном виде
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "preprocessor.joblib"
                joblib.dump(preprocessor, path)
                mlflow.log_artifact(str(path), artifact_path="preprocessor")

        if flavor == "sklearn":
            mlflow.sklearn.log_model(model, name="model",
                                     serialization_format="cloudpickle")
        elif flavor == "catboost":
            mlflow.catboost.log_model(model, name="model")
        else:
            raise ValueError(f"Неизвестный flavor: {flavor}")