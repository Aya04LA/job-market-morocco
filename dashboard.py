"""Streamlit dashboard. Run with: streamlit run dashboard.py

Every figure comes from the pipeline outputs: jobs_nlp.csv, skills_frequency.csv, metrics.json.
"""

import html
import io
import json
import logging
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from matching import fold, is_technical, missing_skills, rank_jobs, search_mask
from skills import SKILL_TO_CATEGORY, extract_skills

logger = logging.getLogger(__name__)
HERE = Path(__file__).parent

st.set_page_config(page_title="Emploi Maroc · Intelligence", page_icon="🇲🇦", layout="wide",
                   initial_sidebar_state="auto")

# =============================================================================
# THEME: same colours as .streamlit/config.toml, for the custom HTML and the charts
# =============================================================================
THEMES = {
    "dark": {
        "card": "#1e1e2e", "border": "#2e2e45", "text": "#e8e8f0", "text2": "#a5a5c0",
        "accent": "#a89fff", "accent2": "#ff6b9d", "tag_bg": "#2e2e45", "good": "#00d4aa",
        "template": "plotly_dark", "scale": ["#4a4380", "#a89fff"],
        "series": ["#a89fff", "#ff6b9d", "#00d4aa", "#ffd166", "#5bc0eb", "#f79d65", "#c3e88d", "#d4a5ff"],
    },
    "light": {
        "card": "#ffffff", "border": "#f8bbd0", "text": "#2d1b2e", "text2": "#6d4c6b",
        "accent": "#ad1457", "accent2": "#e91e8c", "tag_bg": "#fce4ec", "good": "#00796b",
        "template": "plotly_white", "scale": ["#f48fb1", "#ad1457"],
        "series": ["#ad1457", "#00796b", "#5e35b1", "#ef6c00", "#0277bd", "#e91e8c", "#558b2f", "#6d4c41"],
    },
}
T = THEMES["light" if st.context.theme.type == "light" else "dark"]

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&display=swap');
.block-container {{ padding-top: 3.5rem; max-width: 1400px; }}
.kpi-card, .match-card {{
    background: {T['card']}; border: 1px solid {T['border']}; border-radius: 14px;
    padding: 16px 20px; margin-bottom: 12px; color: {T['text']};
}}
.kpi-card {{ text-align: center; }}
.kpi-number {{ font-family: 'DM Serif Display', serif; font-size: 2rem; color: {T['accent']}; line-height: 1.1; }}
.kpi-label {{ font-size: 0.8rem; color: {T['text2']}; font-weight: 500; }}
.section-title {{
    font-family: 'DM Serif Display', serif; font-size: 1.4rem; color: {T['text']};
    margin: 1.2rem 0 0.8rem; padding-bottom: 6px; border-bottom: 2px solid {T['accent']}; display: inline-block;
}}
.skill-tag {{
    display: inline-block; background: {T['tag_bg']}; color: {T['text']}; border: 1px solid {T['border']};
    border-radius: 20px; padding: 3px 12px; font-size: 0.8rem; margin: 2px;
}}
.skill-tag.missing {{ border-color: {T['accent2']}; }}
.bar {{ background: {T['border']}; border-radius: 8px; height: 8px; overflow: hidden; margin: 8px 0; }}
.bar > div {{ height: 100%; background: {T['good']}; }}
.muted {{ color: {T['text2']}; font-size: 0.85rem; }}
.page-header {{
    background: linear-gradient(135deg, {T['accent']}22, {T['accent2']}11);
    border: 1px solid {T['border']}; border-radius: 18px; padding: 22px 28px; margin-bottom: 20px;
}}
.page-header h1 {{ font-family: 'DM Serif Display', serif; font-size: 1.9rem; color: {T['text']}; margin: 0; padding: 0; }}
.page-header p {{ color: {T['text2']}; margin: 6px 0 0; }}
</style>
""", unsafe_allow_html=True)


# =============================================================================
# DATA
# =============================================================================
def _mtime(name):
    path = HERE / name
    return path.stat().st_mtime if path.exists() else None


@st.cache_data
def load_data(_version):
    jobs = pd.read_csv(HERE / "jobs_nlp.csv", encoding="utf-8-sig")
    jobs["skills_str"] = jobs["skills_str"].fillna("")
    jobs["skills_list"] = jobs["skills_str"].apply(lambda s: [x for x in s.split(" | ") if x])
    columns = ["title", "company", "description_clean", "skills_str"]
    jobs["search_index"] = jobs[columns].fillna("").agg(" ".join, axis=1).apply(fold)
    skill_freq = pd.read_csv(HERE / "skills_frequency.csv", encoding="utf-8-sig")
    metrics = json.loads((HERE / "metrics.json").read_text(encoding="utf-8"))
    return jobs, skill_freq, metrics


FILES = ("jobs_nlp.csv", "skills_frequency.csv", "metrics.json")
if any(_mtime(f) is None for f in FILES):
    st.error("Les données ne sont pas encore disponibles. (Développeur : lancez "
             "`python run_pipeline.py --skip-scrape`.)")
    st.stop()
df, sf, METRICS = load_data(tuple(_mtime(f) for f in FILES))

SOURCE_NAMES = {"rekrute": "Rekrute", "emploi_ma": "Emploi.ma", "dreamjob": "Dreamjob"}
MONTHS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août",
          "septembre", "octobre", "novembre", "décembre"]


def date_fr(iso):
    year, month, day = iso[:10].split("-")
    return f"{int(day)} {MONTHS[int(month) - 1]} {year}"


SOURCES = " et ".join(SOURCE_NAMES.get(s, s) for s in METRICS["data"]["sources"])
SNAPSHOT = f"{SOURCES}, au {date_fr(METRICS['data']['scraped_to'])}"


# =============================================================================
# HELPERS. Scraped and user text goes through esc() before any HTML.
# =============================================================================
def esc(value):
    return html.escape("" if pd.isna(value) else str(value))


def page_header(title, subtitle):
    st.markdown(f"<div class='page-header'><h1>{title}</h1><p>{subtitle}</p></div>", unsafe_allow_html=True)


def section(title):
    st.markdown(f"<div class='section-title'>{title}</div>", unsafe_allow_html=True)


def kpis(items):
    for col, (value, label) in zip(st.columns(len(items)), items):
        col.markdown(f"<div class='kpi-card'><div class='kpi-number'>{value}</div>"
                     f"<div class='kpi-label'>{label}</div></div>", unsafe_allow_html=True)


def tags(names, css=""):
    return " ".join(f"<span class='skill-tag {css}'>{esc(n)}</span>" for n in names)


def known(value, fallback="Non précisé"):
    return fallback if pd.isna(value) or str(value).strip() in ("", "N/A") else str(value)


def salary(job):
    low, high = job["salary_low"], job["salary_high"]
    if pd.isna(high):
        return "Non communiqué"
    amount = lambda n: f"{int(n):,}".replace(",", " ")
    if pd.isna(low):
        return f"Moins de {amount(high)} DH/mois"
    return f"{amount(low)} DH/mois" if low == high else f"{amount(low)} – {amount(high)} DH/mois"


def bar_chart(data, x, y, height, **kwargs):
    fig = px.bar(data, x=x, y=y, orientation="h", template=T["template"], text=x,
                 color_discrete_sequence=T["series"], labels={x: "Offres", y: ""}, **kwargs)
    fig.update_yaxes(categoryorder="total ascending", title="")
    fig.update_xaxes(visible=False)
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color=T["text"],
                      margin=dict(l=0, r=10, t=30, b=0), height=height, dragmode=False,
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", title=""))
    # theme=None: otherwise Streamlit replaces the template and its text colours
    st.plotly_chart(fig, theme=None, width="stretch", config={"displayModeBar": False})


# =============================================================================
# PAGES
# =============================================================================
def overview():
    page_header("Le marché de l'emploi au Maroc 🇲🇦", f"{len(df)} offres analysées ({SNAPSHOT})")

    cities = df[~df["location_clean"].isin(
        ["Tout le Maroc", "International", "Région indifférente", "Télétravail", "Non spécifié"])]
    sectors = df[~df["sector_final"].isin(["Non spécifié", "Autre"])]
    kpis([
        (len(df), "Offres analysées"),
        (sectors["sector_final"].nunique(), "Secteurs"),
        (cities["location_clean"].nunique(), "Villes et régions"),
        (len(sf), "Compétences différentes"),
    ])

    left, right = st.columns(2)
    with left:
        section("Compétences techniques les plus demandées")
        bar_chart(sf[sf["skill"].apply(is_technical)].head(15), "count", "skill", 460, color="category",
                  hover_data={"pct_jobs": True})
    with right:
        section("Offres par secteur")
        counts = sectors.assign(origine=sectors["sector_predicted"].map(
            {True: "Prédit par le modèle", False: "Indiqué dans l'annonce"}))
        counts = counts.groupby(["sector_final", "origine"]).size().reset_index(name="count")
        bar_chart(counts, "count", "sector_final", 460, color="origine")
        st.caption(f"{len(df) - len(sectors)} offres sans secteur identifiable ne sont pas affichées.")

    left, right = st.columns(2)
    with left:
        section("Offres par ville")
        bar_chart(cities["location_clean"].value_counts().head(12).reset_index(), "count", "location_clean", 380)
    with right:
        section("Savoir-être et langues")
        bar_chart(sf[~sf["skill"].apply(is_technical)].head(12), "count", "skill", 380, color="category")

    section("Types de contrat")
    bar_chart(df["contract_clean"].value_counts().reset_index(), "count", "contract_clean", 240)


def explorer():
    page_header("Explorer les offres 🔍", f"Données : {SNAPSHOT}. Certaines annonces ont pu expirer.")

    f1, f2, f3, f4 = st.columns(4)
    options = lambda col: sorted(df[col].dropna().unique())
    sector = f1.selectbox("Secteur", ["Tous", *options("sector_final")])
    city = f2.selectbox("Ville", ["Toutes", *options("location_clean")])
    contract = f3.selectbox("Contrat", ["Tous", *options("contract_clean")])
    query = f4.text_input("Recherche", placeholder="ex : Python, comptable, C++")

    mask = search_mask(df["search_index"], query)
    if sector != "Tous":
        mask &= df["sector_final"] == sector
    if city != "Toutes":
        mask &= df["location_clean"] == city
    if contract != "Tous":
        mask &= df["contract_clean"] == contract
    found = df[mask]

    if found.empty:
        st.info("Aucune offre ne correspond. Essayez un mot plus général ou retirez un filtre.")
        return
    st.markdown(f"**{len(found)} offre{'s' if len(found) > 1 else ''}**")

    label = lambda i: f"{df.at[i, 'title']} · {known(df.at[i, 'company'])} · {df.at[i, 'location_clean']}"
    chosen = st.selectbox("Voir le détail d'une offre", found.index, format_func=label)
    job = df.loc[chosen]

    with st.container(border=True):
        st.subheader(job["title"])
        left, right = st.columns([2, 1])
        with left:
            st.link_button("Voir l'annonce originale ↗", job["url"])
            text = known(job["description_clean"], "Pas de description.")
            st.text(text[:1500] + ("…" if len(text) > 1500 else ""))
        with right:
            predicted = " (prédit par le modèle)" if job["sector_predicted"] else ""
            for name, value in {
                "🏢 Entreprise": known(job["company"]),
                "📍 Ville": job["location_clean"],
                "🗂️ Secteur": f"{job['sector_final']}{predicted}",
                "📝 Contrat": job["contract_clean"],
                "🎓 Formation": known(job["education"]),
                "⏱️ Expérience": known(job["experience"]),
                "💰 Salaire": salary(job),
            }.items():
                st.markdown(f"<b>{name}</b> : {esc(value)}", unsafe_allow_html=True)
            st.markdown("**Compétences détectées**")
            st.markdown(tags(job["skills_list"]) or "Aucune", unsafe_allow_html=True)

    section("Toutes les offres trouvées")
    st.dataframe(
        found[["title", "company", "location_clean", "sector_final", "contract_clean", "skills_str", "url"]],
        hide_index=True, width="stretch", height=420,
        column_config={
            "title": st.column_config.TextColumn("Titre", width="medium"), "company": "Entreprise",
            "location_clean": "Ville", "sector_final": "Secteur", "contract_clean": "Contrat",
            "skills_str": "Compétences", "url": st.column_config.LinkColumn("Annonce", display_text="Ouvrir"),
        },
    )


def read_cv(uploaded):
    data = uploaded.getvalue()
    if uploaded.name.lower().endswith(".pdf"):
        try:
            from pdfminer.high_level import extract_text
            return extract_text(io.BytesIO(data))
        except Exception:
            logger.exception("Unreadable PDF")
            return ""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="ignore")


def cv_analysis():
    page_header("Analyse de CV 📄", "Vos compétences comparées à celles que demandent les offres")
    uploaded = st.file_uploader("Déposez votre CV (PDF ou TXT)", type=["pdf", "txt"])
    st.caption("Votre CV est analysé en mémoire : il n'est ni enregistré, ni transmis à un autre service.")
    if not uploaded:
        return

    text = read_cv(uploaded)
    if not text.strip():
        st.error("Aucun texte trouvé dans ce fichier. S'il s'agit d'un PDF scanné, "
                 "exportez-le depuis Word ou Google Docs.")
        return
    cv = extract_skills(text)
    if not cv:
        st.warning("Aucune compétence de notre dictionnaire n'a été trouvée dans ce CV. "
                   "Nommez vos outils et savoir-faire explicitement (Excel, Python, comptabilité…).")
        return

    top = sf[sf["skill"].apply(is_technical)].head(50)["skill"]
    technical = [s for s in cv if is_technical(s)]
    kpis([
        (len(cv), "Compétences détectées"),
        (len(technical), "dont techniques"),
        (f"{top.isin(cv).sum()} / {len(top)}", "compétences techniques les plus demandées"),
    ])
    st.caption("Repères tirés de nos offres : ce n'est pas le score d'un logiciel de recrutement (ATS). "
               "Aucun candidat n'a besoin de couvrir toute la liste.")

    matches = rank_jobs(df, cv)
    left, right = st.columns(2)
    with left:
        section("Compétences détectées")
        by_category = {}
        for skill in cv:
            by_category.setdefault(SKILL_TO_CATEGORY[skill], []).append(skill)
        for category, names in by_category.items():
            st.markdown(f"**{category}**")
            st.markdown(tags(names), unsafe_allow_html=True)

        section("À envisager pour ces offres")
        missing = missing_skills(rank_jobs(df, cv, limit=30), cv)
        if missing:
            st.caption("Demandées par les 30 offres les plus proches de votre profil, absentes de votre CV.")
            st.markdown(tags([f"{s} ({n})" for s, n in missing], "missing"), unsafe_allow_html=True)
        else:
            st.markdown("Rien à signaler : votre CV couvre les compétences techniques de ces offres.")

    with right:
        section("Offres les plus proches")
        if matches.empty:
            st.info("Aucune offre ne partage de compétence avec ce CV.")
        for _, job in matches.iterrows():
            shared = [s for s in job["skills_list"] if s in cv]
            total = len(job["skills_list"])
            st.markdown(f"""<div class='match-card'><b>{esc(job['title'])}</b>
<div class='muted'>{esc(known(job['company']))} · {esc(job['location_clean'])}</div>
<div class='bar'><div style='width:{100 * len(shared) / total:.0f}%'></div></div>
<div class='muted'>{len(shared)} compétence(s) sur {total} : {esc(', '.join(shared))}</div>
<a href='{esc(job['url'])}' target='_blank' rel='noopener'>Voir l'annonce ↗</a></div>""", unsafe_allow_html=True)


def model_page():
    clf = METRICS["classifier"]
    decimal = lambda x: f"{x:.2f}".replace(".", ",")
    page_header("Le modèle de classification 🤖",
                "Il devine le secteur des offres publiées sans secteur, à partir du titre et du texte")
    kpis([
        (decimal(clf["f1_macro"]), "F1 macro"),
        (decimal(clf["baseline_f1_macro"]), "F1 macro sans modèle"),
        (f"{clf['accuracy']:.0%}", "Bonnes réponses"),
        (clf["n_train"], "Offres d'entraînement"),
    ])
    st.markdown(f"""
- **Évaluation** : validation croisée en {clf['n_folds']} parties. Les offres d'un même employeur restent dans
  la même partie, pour ne pas tester le modèle sur des annonces quasi identiques à celles qu'il a vues.
- **Référence sans modèle** : répondre toujours le secteur le plus fréquent donne
  {clf['baseline_accuracy']:.0%} de bonnes réponses.
- **Prudence** : le modèle ne répond que s'il est sûr à {clf['threshold']:.0%} au moins. Il a donc complété
  {clf['n_predicted']} offres sur {clf['n_to_predict']} ; les autres restent « Non spécifié ».
""")
    section("Résultat par secteur")
    table = pd.DataFrame(clf["per_class"]).sort_values("f1", ascending=False)
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "sector": "Secteur", "support": "Offres d'entraînement",
        "f1": st.column_config.ProgressColumn("F1", min_value=0, max_value=1, format="%.2f")})
    st.markdown("Le modèle est bien meilleur sur les secteurs les plus représentés que sur les petits : "
                "quelques dizaines d'offres, souvent d'un seul employeur, ne suffisent pas pour généraliser.")
    section("Pourquoi TF-IDF et régression logistique ?")
    st.markdown(f"Avec {clf['n_train']} exemples, un modèle simple s'entraîne en quelques secondes et permet de "
                "voir quels mots pèsent dans chaque décision. Un modèle de type BERT n'a pas été testé.")


CHAT_MODES = {
    "Marché de l'emploi": {
        "role": "Tu es analyste du marché de l'emploi au Maroc. Appuie-toi sur les chiffres fournis et dis-le "
                "quand ils ne permettent pas de répondre.",
        "suggestions": ["Quelles compétences techniques sont les plus demandées ?",
                        "Quels secteurs recrutent le plus ?",
                        "Quelles villes publient le plus d'offres ?"],
    },
    "Conseils CV": {
        "role": "Tu es coach CV pour le marché marocain. Aide à rédiger les expériences et projets, et à choisir "
                "les compétences à mettre en avant. N'invente jamais d'expérience.",
        "suggestions": ["Comment présenter un projet de machine learning sur mon CV ?",
                        "Comment valoriser un stage de deux mois ?",
                        "Comment adapter mon CV à une offre ?"],
    },
}


def chat_context():
    listing = lambda series, n: ", ".join(f"{k} ({v})" for k, v in series.head(n).items())
    skills = sf[sf["skill"].apply(is_technical)].set_index("skill")["count"]
    return (f"Données : {len(df)} offres ({SNAPSHOT}). Ce ne sont pas des données en temps réel.\n"
            f"Compétences techniques (nombre d'offres) : {listing(skills, 15)}\n"
            f"Secteurs : {listing(df['sector_final'].value_counts(), 10)}\n"
            f"Villes : {listing(df['location_clean'].value_counts(), 10)}\n"
            "Réponds en français, en 200 mots au maximum, et redirige poliment les questions hors sujet.")


def chatbot():
    page_header("Assistant IA 💬", "Questions sur le marché de l'emploi au Maroc et conseils pour votre CV")
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        st.info("L'assistant est indisponible pour le moment. Les autres pages fonctionnent normalement.")
        return

    mode = st.radio("Sujet", list(CHAT_MODES), horizontal=True)
    history = st.session_state.setdefault(f"chat_{mode}", [])
    question = None
    if not history:
        st.markdown("Quelques idées pour commencer :")
        for suggestion in CHAT_MODES[mode]["suggestions"]:
            if st.button(suggestion):
                question = suggestion
    question = st.chat_input("Votre question") or question

    for message in history:
        st.chat_message(message["role"]).markdown(message["content"])

    if question:
        st.chat_message("user").markdown(question)
        messages = [{"role": "system", "content": f"{CHAT_MODES[mode]['role']}\n{chat_context()}"},
                    *history[-10:], {"role": "user", "content": question}]
        try:
            from groq import Groq
            with st.spinner("Réflexion en cours…"):
                reply = Groq(api_key=api_key).chat.completions.create(
                    model=os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant"),
                    messages=messages, max_tokens=500, temperature=0.4,
                ).choices[0].message.content.strip()
        except Exception:
            logger.exception("Groq request failed")
            st.error("L'assistant n'a pas pu répondre. Réessayez dans un instant.")
            return
        history += [{"role": "user", "content": question}, {"role": "assistant", "content": reply}]
        st.rerun()

    if history and st.button("Effacer la conversation"):
        history.clear()
        st.rerun()


# =============================================================================
# NAVIGATION
# =============================================================================
page = st.navigation([
    st.Page(overview, title="Vue d'ensemble", icon="🏠", default=True),
    st.Page(explorer, title="Explorer les offres", icon="🔍"),
    st.Page(cv_analysis, title="Analyse de CV", icon="📄", url_path="cv"),
    st.Page(model_page, title="Le modèle", icon="🤖", url_path="modele"),
    st.Page(chatbot, title="Assistant IA", icon="💬", url_path="assistant"),
])
with st.sidebar:
    st.markdown("### 🇲🇦 Emploi Maroc")
    st.caption(f"{len(df)} offres · {SNAPSHOT}")
    st.caption("Mode clair ou sombre : menu ⋮ > Settings")
page.run()
