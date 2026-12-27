"""Search and CV-matching logic, kept free of Streamlit so it can be tested."""

import unicodedata

from skills import SKILL_TO_CATEGORY, SOFT_CATEGORIES

SOFT_WEIGHT = 0.1   # nearly every ad asks for "rigueur"; it says little about fit


def fold(text):
    """Lowercase and drop accents, so "ingenieur" finds "Ingénieur"."""
    text = unicodedata.normalize("NFKD", str(text).lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def search_mask(index, query):
    """`index` is a Series of folded text. Every word of the query must appear, literally."""
    mask = index.notna()
    for word in fold(query).split():
        mask &= index.str.contains(word, regex=False)
    return mask


def is_technical(skill):
    return SKILL_TO_CATEGORY.get(skill) not in SOFT_CATEGORIES


def _weight(skills):
    return sum(1 if is_technical(s) else SOFT_WEIGHT for s in skills)


def rank_jobs(jobs, cv_skills, limit=8):
    """Jobs whose requested skills the CV covers best.

    The +2 keeps an ad that lists a single skill from beating one where 6 of 7 match.
    """
    cv_skills = set(cv_skills)
    score = jobs["skills_list"].apply(lambda wanted: _weight(cv_skills & set(wanted)) / (_weight(wanted) + 2))
    ranked = jobs.assign(match_score=score)
    ranked = ranked[ranked["match_score"] > 0].drop_duplicates(["title", "company", "location_clean"])
    return ranked.nlargest(limit, "match_score")


def missing_skills(matches, cv_skills, limit=10):
    """Technical skills the best-matching jobs ask for and the CV lacks, most frequent first."""
    counts = {}
    for wanted in matches["skills_list"]:
        for skill in set(wanted) - set(cv_skills):
            if is_technical(skill):
                counts[skill] = counts.get(skill, 0) + 1
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
