"""Skill extraction, sector classification and the summary files read by the dashboard.

Outputs: jobs_nlp.csv, skills_frequency.csv, metrics.json
"""

import json
import logging
from collections import Counter
from datetime import datetime, timezone

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from data_cleaning import load_and_clean
from skills import SKILL_TO_CATEGORY, extract_skills

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

UNKNOWN_SECTORS = {"Non spécifié", "Autre"}
CONFIDENCE_THRESHOLD = 0.40     # below this, the job stays "Non spécifié"
N_FOLDS = 5
MODEL_PARAMS = {"ngram_range": (1, 2), "max_features": 8000, "min_df": 2, "C": 5}

OUTPUTS = ("jobs_nlp.csv", "skills_frequency.csv", "metrics.json")


def run_skill_extraction(df):
    """Add skills, skills_str, skills_count and top_skill_category."""
    df = df.copy()
    df["skills"] = df["description_clean"].fillna("").apply(extract_skills)
    df["skills_str"] = df["skills"].str.join(" | ")
    df["skills_count"] = df["skills"].str.len()
    df["top_skill_category"] = df["skills"].apply(
        lambda found: Counter(SKILL_TO_CATEGORY[s] for s in found).most_common(1)[0][0] if found else "N/A"
    )
    logger.info(f"Skills: {df['skills_count'].mean():.1f} per job, {(df['skills_count'] == 0).sum()} jobs with none")
    return df


def build_model():
    """TF-IDF + logistic regression: suited to a few hundred examples and easy to inspect."""
    return make_pipeline(
        TfidfVectorizer(ngram_range=MODEL_PARAMS["ngram_range"], max_features=MODEL_PARAMS["max_features"],
                        min_df=MODEL_PARAMS["min_df"], sublinear_tf=True, strip_accents="unicode"),
        LogisticRegression(C=MODEL_PARAMS["C"], max_iter=1000, class_weight="balanced", random_state=42),
    )


def _text(df):
    return df["title"].fillna("") + " " + df["description_clean"].fillna("")


def _groups(df):
    """Same employer, or same ad text when the employer is hidden: never split across folds."""
    opening = df["description_clean"].fillna("").str[:150]
    return df["company"].where(df["company"] != "Confidentiel", opening)


def train_sector_classifier(df):
    """Fit on jobs whose sector is known. Returns (model, evaluation)."""
    train = df[~df["sector_clean"].isin(UNKNOWN_SECTORS)]
    sizes = train["sector_clean"].value_counts()
    train = train[train["sector_clean"].isin(sizes[sizes >= N_FOLDS].index)]
    X, y = _text(train), train["sector_clean"]

    folds = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    split = dict(groups=_groups(train), cv=folds)
    pred = cross_val_predict(build_model(), X, y, **split)
    baseline = cross_val_predict(DummyClassifier(strategy="most_frequent"), X, y, **split)

    labels = sorted(y.unique())
    per_class = f1_score(y, pred, labels=labels, average=None, zero_division=0)
    evaluation = {
        "f1_macro": round(f1_score(y, pred, average="macro", zero_division=0), 3),
        "f1_weighted": round(f1_score(y, pred, average="weighted", zero_division=0), 3),
        "accuracy": round(accuracy_score(y, pred), 3),
        "baseline_f1_macro": round(f1_score(y, baseline, average="macro", zero_division=0), 3),
        "baseline_accuracy": round(accuracy_score(y, baseline), 3),
        "n_train": len(train),
        "n_folds": N_FOLDS,
        "per_class": [
            {"sector": name, "f1": round(float(f1), 3), "support": int((y == name).sum())}
            for name, f1 in zip(labels, per_class)
        ],
    }
    logger.info(f"Classifier: macro-F1 {evaluation['f1_macro']} (majority baseline {evaluation['baseline_f1_macro']})")
    return build_model().fit(X, y), evaluation


def predict_missing_sectors(df, model):
    """Fill unknown sectors when the model is confident enough."""
    df = df.copy()
    df["sector_final"] = df["sector_clean"]
    df["sector_predicted"] = False
    df["sector_confidence"] = 1.0

    todo = df.index[df["sector_clean"].isin(UNKNOWN_SECTORS)]
    if len(todo):
        probs = model.predict_proba(_text(df.loc[todo]))
        confidence = pd.Series(probs.max(axis=1), index=todo)
        labels = pd.Series(model.classes_[probs.argmax(axis=1)], index=todo)
        kept = confidence.index[confidence >= CONFIDENCE_THRESHOLD]
        df.loc[kept, "sector_final"] = labels[kept]
        df.loc[kept, "sector_predicted"] = True
        df.loc[kept, "sector_confidence"] = confidence[kept].round(3)
        logger.info(f"Sectors predicted: {len(kept)}/{len(todo)} above {CONFIDENCE_THRESHOLD}")
    return df


def compute_skill_frequency(df):
    counts = Counter(skill for found in df["skills"] for skill in found)
    return pd.DataFrame(
        [{"skill": s, "count": n, "category": SKILL_TO_CATEGORY[s], "pct_jobs": round(n / len(df) * 100, 1)}
         for s, n in counts.most_common()],
        columns=["skill", "count", "category", "pct_jobs"],
    )


def build_metrics(df, evaluation):
    """Everything the dashboard states about the data and the model."""
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": {
            "n_jobs": len(df),
            "sources": {k: int(v) for k, v in df["source"].value_counts().items()},
            "scraped_from": df["scraped_at"].min()[:10],
            "scraped_to": df["scraped_at"].max()[:10],
        },
        "classifier": {
            **evaluation,
            "threshold": CONFIDENCE_THRESHOLD,
            "n_to_predict": int(df["sector_clean"].isin(UNKNOWN_SECTORS).sum()),
            "n_predicted": int(df["sector_predicted"].sum()),
        },
    }


def run_nlp_pipeline(db_path="jobs.db"):
    """Run every step and write OUTPUTS. Returns (df, skill_freq, metrics, model)."""
    df = run_skill_extraction(load_and_clean(db_path))
    model, evaluation = train_sector_classifier(df)
    df = predict_missing_sectors(df, model)
    skill_freq = compute_skill_frequency(df)
    metrics = build_metrics(df, evaluation)

    df.drop(columns=["skills"]).to_csv(OUTPUTS[0], index=False, encoding="utf-8-sig")
    skill_freq.to_csv(OUTPUTS[1], index=False, encoding="utf-8-sig")
    with open(OUTPUTS[2], "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    logger.info(f"Saved {', '.join(OUTPUTS)}")
    return df, skill_freq, metrics, model


if __name__ == "__main__":
    run_nlp_pipeline()
