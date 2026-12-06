"""Republica la misma estimación del panel con contrato pyfunc probabilístico; no ajusta ni evalúa test."""
import argparse

import mlflow
import numpy as np
from mlflow import MlflowClient

from src.config import EXPERIMENT_PANEL, REGISTERED_PANEL, ROOT
from src.panel import FEATURES_MAIN, load_panel
from src.panel_models import to_float
from src.panel_serving import positive_probability, probability_model_options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-version", required=True)
    args = parser.parse_args()
    client = MlflowClient()
    previous = client.get_model_version_by_alias(REGISTERED_PANEL, "candidate")
    if previous.version != args.from_version:
        parser.error(f"candidate apunta a {previous.version}, no a {args.from_version}")
    old_model = mlflow.sklearn.load_model(f"models:/{REGISTERED_PANEL}/{previous.version}")
    panel, _ = load_panel(ROOT)
    X = to_float(panel.loc[panel["particion"].isin(["train", "val", "futuro"])], FEATURES_MAIN)
    expected = old_model.predict_proba(X)[:, 1]
    mlflow.set_experiment(EXPERIMENT_PANEL)
    with mlflow.start_run(run_name=f"panel-v{previous.version}-contrato-probabilidades"):
        mlflow.set_tags({"stage": "serving-contract-migration", "source_model_version": previous.version,
                         "source_run_id": previous.run_id})
        info = mlflow.sklearn.log_model(old_model, name="model", **probability_model_options(old_model, X))
        generic = mlflow.pyfunc.load_model(info.model_uri)
        np.testing.assert_allclose(positive_probability(generic.predict(X)), expected, rtol=0, atol=1e-12)
        new = mlflow.register_model(info.model_uri, REGISTERED_PANEL)
        uri = f"models:/{REGISTERED_PANEL}/{new.version}"
        np.testing.assert_allclose(positive_probability(mlflow.pyfunc.load_model(uri).predict(X)),
                                   expected, rtol=0, atol=1e-12)
        client.set_model_version_tag(REGISTERED_PANEL, new.version, "source_model_version", previous.version)
        client.set_model_version_tag(REGISTERED_PANEL, new.version, "evaluated_model_version",
                                     previous.tags.get("evaluated_model_version",
                                                       previous.tags.get("source_model_version", previous.version)))
        client.set_model_version_tag(REGISTERED_PANEL, new.version, "evaluation_run_id",
                                     previous.tags.get("evaluation_run_id", previous.run_id))
        if client.get_model_version_by_alias(REGISTERED_PANEL, "candidate").version != previous.version:
            raise RuntimeError("El alias cambió durante la verificación; no se promovió la nueva versión")
        client.set_registered_model_alias(REGISTERED_PANEL, "candidate", new.version)
        if client.get_model_version_by_alias(REGISTERED_PANEL, "candidate").version != new.version:
            raise RuntimeError("No se verificó la promoción")
    print(f"candidate: v{previous.version} -> v{new.version}; paridad a 1e-12 en {len(X)} filas fuera de test")


if __name__ == "__main__":
    main()
