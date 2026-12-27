import json

import pandas as pd
import pytest

import run_pipeline
import scraper_dreamjob
import scraper_rekrute
from nlp_pipeline import _groups


@pytest.fixture
def no_token(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)


def _down(**_):
    raise RuntimeError("down")


def test_fails_when_every_source_fails(monkeypatch, no_token):
    monkeypatch.setattr(scraper_rekrute, "scrape_rekrute", _down)
    monkeypatch.setattr(scraper_dreamjob, "scrape_dreamjob", _down)
    assert run_pipeline.main([]) == 1


def test_one_source_is_enough(monkeypatch):
    monkeypatch.setattr(scraper_rekrute, "scrape_rekrute", _down)
    monkeypatch.setattr(scraper_dreamjob, "scrape_dreamjob", lambda **_: pd.DataFrame())
    assert run_pipeline.scrape_all(1, "unused.db") == 1


def test_publish_only_needs_a_token(no_token):
    assert run_pipeline.main(["--publish-only"]) == 1


def test_rekrute_card():
    from bs4 import BeautifulSoup
    card = BeautifulSoup("""<li class="post-id"><h3><a href="/offre-1.html">Data Analyst | Rabat (Maroc)</a></h3>
        <em>Publication : du 14/04/2026 au 14/06/2026</em></li>""", "html.parser")
    job = scraper_rekrute.parse_job_card(card)
    assert job["url"] == "https://www.rekrute.com/offre-1.html"
    assert job["posted_date"] == "2026-04-14"


def test_dreamjob_contract():
    assert scraper_dreamjob._contract("Comptable", "Poste en CDI après un stage de formation") == "CDI"
    assert scraper_dreamjob._contract("Offre de stage", "") == "Stage"


def test_same_employer_or_text_shares_a_group():
    df = pd.DataFrame({"company": ["A", "A", "Confidentiel", "Confidentiel"],
                       "description_clean": ["x", "y", "même texte", "même texte"]})
    assert _groups(df).nunique() == 2


def test_committed_outputs_agree():
    metrics = json.load(open("metrics.json", encoding="utf-8"))
    df = pd.read_csv("jobs_nlp.csv", encoding="utf-8-sig")
    assert metrics["data"]["n_jobs"] == len(df)
    assert metrics["classifier"]["n_predicted"] == df["sector_predicted"].sum()
    assert not df["description"].str.contains(r"[\w.]+@[\w-]+\.\w", na=False).any()
