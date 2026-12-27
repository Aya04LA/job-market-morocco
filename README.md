# 🇲🇦 Job Market Morocco

An end-to-end data pipeline for the Moroccan job market: it scrapes job boards, extracts skills with NLP,
predicts missing sectors with a machine-learning model, and serves the results in an interactive
Streamlit dashboard (in French) with a CV analyzer and an AI career assistant.

> **Status: complete, no longer collecting data.** The repo ships a snapshot of 600 ads collected from
> Rekrute (426) and Emploi.ma (174) between 19 and 24 April 2026. The Dreamjob scraper replaced Emploi.ma
> later, so the snapshot has no Dreamjob ads.

**Demo:** [Hugging Face Space](https://huggingface.co/spaces/yaya11111111111111/job-market-morocco)

| Overview | CV analysis |
| --- | --- |
| ![Overview: top technical skills and jobs by sector](docs/overview.png) | ![CV analysis: detected skills and closest jobs](docs/cv.png) |

## Results

- **Sectors:** Industry and Finance lead, ahead of IT & Tech, among ads whose sector is stated or predicted.
- **Technical skills:** accounting, Excel and audit are requested most; SQL and Python lead the programming languages.
- **Sector classifier** (427 labelled ads, 8 sectors, 5-fold cross-validation):

| | Macro-F1 | Accuracy |
| --- | --- | --- |
| TF-IDF + logistic regression | **0.39** | **0.60** |
| Always the most frequent sector | 0.05 | 0.26 |

Ads from the same employer always stay in the same fold. Without that, near-identical ads sit on both sides
of the split and the score looks better than it is.

### Limitations

- F1 is 0.80 for Finance and 0.74 for IT, but 0.18 to 0.33 for most small sectors and 0 for Health (24 ads, mostly one employer).
- Sector labels come from keyword rules on the job board's own categories, not from manual annotation.
- Skill extraction has not been measured against hand-labelled ads. Ambiguous words ("tableau", "go", "swift")
  only count next to related tools.
- 600 ads from one week describe that week, not the whole market.

## Features

- **Scraping** of [Rekrute](https://www.rekrute.com) (requests + BeautifulSoup) and
  [Dreamjob.ma](https://www.dreamjob.ma) (public WordPress REST API), deduplicated into a SQLite database
- **Skill extraction** with a spaCy `PhraseMatcher`, the same code for job ads and CVs, in French and English
- **Sector classification**: TF-IDF + Logistic Regression fills in jobs posted without a sector
- **Experiment tracking** with MLflow (parameters, cross-validated scores, model and outputs per run)
- **Dashboard** with five pages: market overview, job explorer, CV analysis (PDF or TXT, processed in memory),
  model results, and an assistant (Groq LLM)
- **Privacy**: emails and phone numbers found in ads are masked before anything is saved to the outputs

## Architecture

```
 Rekrute ──┐                                                 ┌──> MLflow (mlflow.db)
           ├─> scrapers ─> jobs.db ─> cleaning + NLP + ML ───┤
 Dreamjob  ┘   (SQLite)                                      └──> jobs_nlp.csv
                                                                  skills_frequency.csv
                                                                  metrics.json
                                                                        │
                                                       Hugging Face Space (dashboard.py)
```

| File | Role |
| --- | --- |
| `scraper_rekrute.py`, `scraper_dreamjob.py` | Scrape listings into `jobs.db` |
| `data_cleaning.py` | Normalize cities, sectors, contracts, companies, salaries; mask contacts |
| `skills.py` | Skill dictionary and extractor |
| `nlp_pipeline.py` | Sector classifier, evaluation, output files |
| `mlflow_tracking.py` | Runs the NLP pipeline as a tracked MLflow experiment |
| `run_pipeline.py` | Orchestrates scrape → NLP → publish |
| `matching.py` | Search and CV matching logic |
| `dashboard.py` | Streamlit app |
| `tests/` | Unit tests and dashboard tests |

## Run locally

Requires Python 3.11.

```bash
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Open the dashboard on the data included in the repo:

```bash
streamlit run dashboard.py
```

Recompute the outputs from the saved database, without scraping:

```bash
python run_pipeline.py --skip-scrape
```

Run everything, scraping included (the scrapers depend on the sites' current layout):

```bash
python run_pipeline.py --max-pages 2
```

Run the tests:

```bash
pip install pytest
pytest
```

Publish the current app and data to the Hugging Face Space (needs `HF_TOKEN`):

```bash
python run_pipeline.py --publish-only
```

### Environment variables

| Variable | Used by | Purpose |
| --- | --- | --- |
| `MAX_PAGES` | pipeline | Pages scraped per site (default 5) |
| `DB_PATH` | pipeline | SQLite path (default `jobs.db`) |
| `HF_TOKEN` | pipeline | Push results to the Space (skipped if unset) |
| `HF_SPACE_REPO` | pipeline | Target Space |
| `GROQ_API_KEY` | dashboard | Enables the assistant |
| `GROQ_MODEL` | dashboard | Groq model (default `llama-3.1-8b-instant`) |
| `MLFLOW_TRACKING_URI` | pipeline | MLflow store (default `sqlite:///mlflow.db`) |

## Automation

`.github/workflows/weekly_pipeline.yml` ran the pipeline every week while the project was active. The schedule
has been removed; the workflow can still be started by hand from the Actions tab.

## Tech stack

Python · pandas · scikit-learn · spaCy · MLflow · BeautifulSoup · Streamlit · Plotly ·
Groq · GitHub Actions · Hugging Face Spaces
