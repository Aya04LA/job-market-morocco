"""Runs the NLP pipeline as an MLflow experiment: parameters, metrics, model and outputs.

View the runs with: mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

import logging
import os
import re

import mlflow
import mlflow.sklearn

from data_cleaning import strip_accents
from nlp_pipeline import CONFIDENCE_THRESHOLD, MODEL_PARAMS, OUTPUTS, run_nlp_pipeline
from skills import SKILL_TO_CATEGORY

logger = logging.getLogger(__name__)

EXPERIMENT_NAME = "job_market_morocco"


def setup_mlflow(tracking_uri=None):
    tracking_uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)


def metric_name(label):
    """MLflow metric names only accept ASCII letters, digits and a few symbols."""
    return re.sub(r"[^A-Za-z0-9]+", "_", strip_accents(label)).strip("_")


def run_tracked_pipeline(db_path="jobs.db"):
    """Returns (df, skill_freq, run_id)."""
    setup_mlflow()
    with mlflow.start_run() as run:
        mlflow.log_params({
            **{k: str(v) for k, v in MODEL_PARAMS.items()},
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "n_skill_patterns": len(SKILL_TO_CATEGORY),
        })
        df, skill_freq, metrics, model = run_nlp_pipeline(db_path)

        clf = metrics["classifier"]
        mlflow.log_metrics({k: v for k, v in clf.items() if isinstance(v, (int, float))})
        mlflow.log_metrics({f"f1_{metric_name(c['sector'])}": c["f1"] for c in clf["per_class"]})
        mlflow.log_metrics({
            "n_jobs_total": len(df),
            "n_jobs_with_skills": int((df["skills_count"] > 0).sum()),
            "avg_skills_per_job": float(df["skills_count"].mean()),
        })
        mlflow.log_metrics({f"sector_{metric_name(s)}": int(n) for s, n in df["sector_final"].value_counts().items()})
        mlflow.sklearn.log_model(model, name="sector_classifier", serialization_format="cloudpickle")
        for path in OUTPUTS:
            mlflow.log_artifact(path)
        logger.info(f"MLflow run {run.info.run_id}")
    return df, skill_freq, run.info.run_id


def load_model_from_run(run_id):
    """Load the sector classifier saved by a past run."""
    setup_mlflow()
    return mlflow.sklearn.load_model(f"runs:/{run_id}/sector_classifier")


if __name__ == "__main__":
    run_tracked_pipeline()
