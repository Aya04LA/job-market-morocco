import pandas as pd
import pytest

from matching import fold, missing_skills, rank_jobs, search_mask
from skills import extract_skills


@pytest.mark.parametrize("text, expected", [
    ("Maîtrise de C++ et C#", {"c++", "c#"}),
    ("French, English and Arabic", {"français", "anglais", "arabe"}),
    ("Reporting avec Tableau et Power BI", {"tableau", "power bi"}),
    ("Suivi du tableau de bord, en vue de développer", set()),
    ("Inscrit au tableau de l'Ordre", set()),
    ("Paiements SWIFT", set()),
    ("Services en Go et Python", {"go", "python"}),
    ("Front Vue / React", {"vue.js", "react"}),
    ("esprit d’équipe", {"travail en équipe"}),
    (None, set()),
])
def test_extract(text, expected):
    assert set(extract_skills(text)) == expected


def test_search_is_literal_and_ignores_accents():
    index = pd.Series(["Ingénieur C++", "Comptable (h/f)"]).apply(fold)
    assert search_mask(index, "ingenieur").tolist() == [True, False]
    assert search_mask(index, "c++").tolist() == [True, False]
    assert search_mask(index, "(").tolist() == [False, True]
    assert search_mask(index, "  ").tolist() == [True, True]


def test_technical_match_beats_soft_match():
    jobs = pd.DataFrame({
        "title": ["Data", "Chef", "Rien"], "company": "X", "location_clean": "Rabat",
        "skills_list": [["python", "sql", "docker"], ["rigueur", "organisation"], ["sap"]],
    })
    cv = ["python", "sql", "rigueur", "organisation"]
    ranked = rank_jobs(jobs, cv)
    assert ranked["title"].tolist() == ["Data", "Chef"]
    assert missing_skills(ranked, cv) == [("docker", 1)]
