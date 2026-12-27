"""Skill dictionary and extractor, shared by the pipeline (job ads) and the dashboard (CVs).

Dictionary matching with spaCy's PhraseMatcher on a blank French tokenizer: there is no
labelled data to train an NER model, and only tokenization is needed, so no model download.
"""

from functools import lru_cache

import spacy
from spacy.matcher import PhraseMatcher

SOFT_CATEGORIES = {"Savoir-être", "Langues"}

SKILLS_BY_CATEGORY = {
    "Langages de programmation": [
        "python", "java", "javascript", "typescript", "c++", "c#", "php",
        "ruby", "swift", "kotlin", "scala", "go", "rust", "matlab",
        "vba", "bash", "shell", "perl", "sql", "plsql", "t-sql",
    ],
    "Web & Frontend": [
        "html", "css", "react", "angular", "vue.js", "node.js", "express.js",
        "django", "flask", "fastapi", "spring", "spring boot", "laravel",
        "symfony", "asp.net", "jquery", "bootstrap", "tailwind", "api rest",
        "graphql", "soap", "json", "xml",
    ],
    "Data & IA": [
        "machine learning", "deep learning", "nlp", "computer vision",
        "scikit-learn", "tensorflow", "keras", "pytorch", "pandas",
        "numpy", "matplotlib", "seaborn", "power bi", "tableau",
        "looker", "spss", "sas", "spark", "hadoop", "data mining",
        "analyse de données", "business intelligence", "etl", "data warehouse",
        "feature engineering", "xgboost", "random forest",
        "traitement de données", "modélisation",
    ],
    "Cloud & DevOps": [
        "docker", "kubernetes", "aws", "azure", "gcp", "jenkins", "gitlab ci",
        "github actions", "ci/cd", "terraform", "ansible", "linux", "unix",
        "nginx", "apache", "mlflow", "airflow", "git", "github", "gitlab",
        "devops", "mlops", "microservices", "kafka", "rabbitmq",
    ],
    "Bases de données": [
        "mysql", "postgresql", "oracle", "sql server", "mongodb", "redis",
        "elasticsearch", "sqlite", "mariadb", "cassandra", "firebase",
    ],
    "Business & Gestion": [
        "gestion de projet", "agile", "scrum", "kanban", "lean", "six sigma",
        "erp", "sap", "salesforce", "crm", "excel", "microsoft office",
        "gestion budgétaire", "contrôle de gestion", "comptabilité",
        "analyse financière", "audit", "fiscalité",
    ],
    "Savoir-être": [
        "communication", "travail en équipe", "leadership", "autonomie",
        "rigueur", "organisation", "adaptabilité", "esprit d'analyse",
        "sens du service", "gestion du stress", "polyvalence", "réactivité",
    ],
    "Langues": [
        "français", "anglais", "arabe", "espagnol", "allemand", "italien",
        "chinois", "bilingue", "trilingue",
    ],
}

SKILL_TO_CATEGORY = {s: cat for cat, skills in SKILLS_BY_CATEGORY.items() for s in skills}

# Other spellings and English equivalents -> dictionary entry
SYNONYMS = {
    "golang": "go", "vuejs": "vue.js", "vue": "vue.js", "nodejs": "node.js",
    "node": "node.js", "expressjs": "express.js", "express": "express.js",
    "react.js": "react", "reactjs": "react", "rest api": "api rest",
    "restful": "api rest", "google cloud": "gcp", "sklearn": "scikit-learn",
    "postgres": "postgresql", "powerbi": "power bi", "pl/sql": "plsql",
    "data analysis": "analyse de données", "project management": "gestion de projet",
    "pack office": "microsoft office", "ms office": "microsoft office",
    "ms excel": "excel", "accounting": "comptabilité",
    "esprit d'équipe": "travail en équipe", "teamwork": "travail en équipe",
    "capacité d'analyse": "esprit d'analyse", "adaptability": "adaptabilité",
    "autonomy": "autonomie", "french": "français", "english": "anglais",
    "arabic": "arabe", "spanish": "espagnol", "german": "allemand",
    "italian": "italien", "chinese": "chinois", "bilingual": "bilingue",
}

# Terms that are usually ordinary words or brands ("tableau de bord", "en vue de",
# bank SWIFT codes...). They only count with one of these words close by.
_CODE = {"python", "java", "javascript", "typescript", "php", "rust", "kotlin", "c++", "golang",
         "docker", "kubernetes", "backend", "microservices"}
_FRONT = {"react", "angular", "javascript", "typescript", "node.js", "nodejs", "html", "css", "mongodb"}
AMBIGUOUS = {
    "tableau": {"bi", "powerbi", "looker", "qlik", "qlikview", "qliksense", "desktop", "software", "sql", "python"},
    "go": _CODE,
    "vue": _FRONT,
    "node": _FRONT,
    "express": _FRONT,
    "swift": {"ios", "kotlin", "objective", "xcode", "java", "mobile"},
    "shell": {"bash", "linux", "unix", "script", "scripts", "scripting", "python"},
    "sas": {"spss", "python", "stata", "sql", "statistiques", "matlab"},
}
WINDOW = 8   # tokens on each side


def _normalize(text):
    return str(text).replace("’", "'").replace("´", "'").lower()


@lru_cache(maxsize=1)
def _matcher():
    nlp = spacy.blank("fr")
    matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
    for term in [*SKILL_TO_CATEGORY, *SYNONYMS]:
        matcher.add(term, [nlp.make_doc(term)])
    return nlp, matcher


def extract_skills(text):
    """Return the sorted dictionary skills found in a text."""
    if not isinstance(text, str) or not text.strip():
        return []
    nlp, matcher = _matcher()
    doc = nlp.make_doc(_normalize(text)[:50000])
    found = set()
    for match_id, start, end in matcher(doc):
        term = nlp.vocab.strings[match_id]
        if term in AMBIGUOUS:
            around = {t.text for t in doc[max(0, start - WINDOW):start]}
            around |= {t.text for t in doc[end:end + WINDOW]}
            following = doc[end].text if end < len(doc) else ""
            if following in {"de", "d'", "des"} or not around & AMBIGUOUS[term]:
                continue
        found.add(SYNONYMS.get(term, term))
    return sorted(found)
