"""Orchestrates scrape -> NLP -> publish.

    python run_pipeline.py                 full run
    python run_pipeline.py --skip-scrape   recompute the outputs from the saved jobs.db
    python run_pipeline.py --publish-only  upload the current app and data to the Space

Exits with an error when no source works, the NLP step fails, or publishing fails.
"""

import argparse
import logging
import os
import sys

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_SPACE = "yaya11111111111111/job-market-morocco"
# The Space's own README.md is left alone: it holds its configuration
SPACE_FILES = [
    "dashboard.py", "matching.py", "skills.py", "requirements.txt", ".streamlit/config.toml",
    "jobs_nlp.csv", "skills_frequency.csv", "metrics.json",
]


def scrape_all(max_pages, db_path):
    """Run each source on its own, so one site being down doesn't skip the other."""
    from scraper_dreamjob import scrape_dreamjob
    from scraper_rekrute import scrape_rekrute

    succeeded = 0
    for name, scrape in [("Rekrute", scrape_rekrute), ("Dreamjob", scrape_dreamjob)]:
        try:
            logger.info(f"{name}: {len(scrape(max_pages=max_pages, db_path=db_path))} new jobs")
            succeeded += 1
        except Exception:
            logger.exception(f"{name} scraping failed")
    return succeeded


def publish(required=False):
    """Upload the app and its data to the Hugging Face Space in one commit."""
    token = os.environ.get("HF_TOKEN")
    if not token:
        if required:
            raise RuntimeError("HF_TOKEN is not set")
        logger.warning("HF_TOKEN not set, skipping publication")
        return False
    from huggingface_hub import HfApi

    repo = os.environ.get("HF_SPACE_REPO", DEFAULT_SPACE)
    HfApi(token=token).upload_folder(
        folder_path=".", repo_id=repo, repo_type="space",
        allow_patterns=SPACE_FILES, commit_message="Update app and data",
    )
    logger.info(f"Published to {repo}")
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-pages", type=int, default=int(os.environ.get("MAX_PAGES", "5")))
    parser.add_argument("--skip-scrape", action="store_true")
    parser.add_argument("--publish-only", action="store_true")
    args = parser.parse_args(argv)
    db_path = os.environ.get("DB_PATH", "jobs.db")

    try:
        if not args.publish_only:
            if not args.skip_scrape and scrape_all(args.max_pages, db_path) == 0:
                logger.error("Every source failed, stopping")
                return 1
            from mlflow_tracking import run_tracked_pipeline
            run_tracked_pipeline(db_path=db_path)
        publish(required=args.publish_only)
    except Exception:
        logger.exception("Pipeline failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
