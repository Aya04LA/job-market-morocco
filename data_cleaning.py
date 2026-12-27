"""Data cleaning: turns raw scraped rows into consistent cities, sectors, contracts,
companies, salaries and plain-text descriptions."""

import re
import sqlite3
import pandas as pd
import logging
import unicodedata

logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
logger = logging.getLogger(__name__)


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def _has_word(keyword: str, text: str) -> bool:
    """Whole-word test on accent-stripped text: "ia" must not match "commercial"."""
    return re.search(rf"(?<!\w){re.escape(strip_accents(keyword))}(?!\w)", text) is not None


def _key(raw: str) -> str:
    return strip_accents(raw.lower())


EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE = re.compile(r"(?:\+212|00212|(?<!\d)0)[\s.\-]?(?:\(0\))?[5-8](?:[\s.\-]?\d){8}(?!\d)")


def redact_contacts(text):
    """Hide emails and Moroccan phone numbers: ads often name a private contact."""
    if not isinstance(text, str):
        return text
    return PHONE.sub("[téléphone masqué]", EMAIL.sub("[e-mail masqué]", text))


# =============================================================================
# 1. LOCATION NORMALIZATION
# Strategy: keyword matching — check if any known city name appears in the
# raw location string, return the clean name. Handles 95%+ of cases.
# =============================================================================

# Maps keywords (lowercase) → clean city name
LOCATION_MAP = {
    "casablanca":   "Casablanca",
    "mohammedia":   "Casablanca",   # same metro area
    "rabat":        "Rabat",
    "salé":         "Rabat",
    "sale":         "Rabat",
    "témara":       "Rabat",
    "temara":       "Rabat",
    "kénitra":      "Kénitra",
    "kenitra":      "Kénitra",
    "tanger":       "Tanger",
    "tétouan":      "Tanger",
    "tetouan":      "Tanger",
    "marrakech":    "Marrakech",
    "fès":          "Fès",
    "fes":          "Fès",
    "meknès":       "Meknès",
    "meknes":       "Meknès",
    "agadir":       "Agadir",
    "oujda":        "Oujda",
    "laâyoune":     "Laâyoune",
    "laayoune":     "Laâyoune",
    "el jadida":    "El Jadida",
    "settat":       "Settat",
    "béni mellal":  "Béni Mellal",
    "beni mellal":  "Béni Mellal",
    "nador":        "Nador",
    "taza":         "Taza",
    "safi":         "Safi",
    "essaouira":    "Essaouira",
}

def extract_city_from_title(title: str) -> str:
    """
    Many Rekrute titles embed the city: "Technicien SI | Rabat (Maroc)"
    Extract the part between | and (Maroc) and try to normalize it.
    Returns "" if nothing useful found.
    """
    if not title:
        return ""
    # Pattern: "| CityName (Maroc)" at end of title
    m = re.search(r'\|\s*([^|]+?)\s*\(maroc\)', title, re.IGNORECASE)
    if m:
        candidate = m.group(1).strip()
        # Try to normalize the extracted city
        for keyword, clean_name in LOCATION_MAP.items():
            if _has_word(keyword, _key(candidate)):
                return clean_name
        return candidate
    return ""


def normalize_location(raw: str, title: str = "") -> str:
    """
    Convert messy location string to clean city name.
    Falls back to extracting city from job title when raw location
    is a count like "1 poste(s)".

    Examples:
      "Casablanca et région - Maroc"  → "Casablanca"
      "Rabat-Salé-Kénitra"            → "Rabat"
      "1 poste(s) - Maroc"            → extracted from title
      "Tout le Maroc - Maroc"         → "Tout le Maroc"
    """
    if not isinstance(raw, str) or not raw or raw == "N/A":
        return "Non spécifié"

    low = raw.lower()

    if _has_word("international", _key(raw)):
        return "International"

    # "tout le maroc" or generic national postings
    if any(k in low for k in ["tout le maroc", "maroc entier", "national"]):
        return "Tout le Maroc"

    # Remote
    if "remote" in low or "télétravail" in low or "teletravail" in low:
        return "Télétravail"

    # Looks like a count, not a city → try title fallback
    if re.match(r'^\d+\s*poste', low):
        from_title = extract_city_from_title(title)
        return from_title if from_title else "Non spécifié"

    # Match against known cities
    for keyword, clean_name in LOCATION_MAP.items():
        if _has_word(keyword, _key(raw)):
            return clean_name

    # Fallback: strip "- Maroc" suffix
    cleaned = re.sub(r'\s*-\s*maroc\s*$', '', raw, flags=re.IGNORECASE).strip()
    return cleaned if cleaned else "Non spécifié"


# =============================================================================
# 2. SECTOR NORMALIZATION
# Rekrute sectors come as "LABEL - Secteur NAME" or just messy text.
# We map them to clean business categories that make sense on a dashboard.
# =============================================================================

SECTOR_MAP = {
    # Public sector first, so "administration publique" does not fall into RH
    "secteur public":       "Secteur Public",
    "fonction publique":    "Secteur Public",
    # IT & Tech
    "informatique":         "IT & Tech",
    "électronique":         "IT & Tech",
    "télécommunication":    "IT & Tech",
    "télécom":              "IT & Tech",
    "internet":             "IT & Tech",
    "digital":              "IT & Tech",
    "numérique":            "IT & Tech",
    "logiciel":             "IT & Tech",
    "software":             "IT & Tech",
    "data":                 "IT & Tech",
    "ia":                   "IT & Tech",
    "intelligence artificielle": "IT & Tech",

    # Finance & Banking
    "banque":               "Finance & Banque",
    "finance":              "Finance & Banque",
    "assurance":            "Finance & Banque",
    "comptabilité":         "Finance & Banque",
    "audit":                "Finance & Banque",
    "immobilier":           "Finance & Banque",

    # Industry & Engineering
    "industries":           "Industrie & Ingénierie",
    "industrie":            "Industrie & Ingénierie",
    "ingénierie":           "Industrie & Ingénierie",
    "btp":                  "Industrie & Ingénierie",
    "construction":         "Industrie & Ingénierie",
    "énergie":              "Industrie & Ingénierie",
    "mines":                "Industrie & Ingénierie",
    "chimie":               "Industrie & Ingénierie",
    "agroalimentaire":      "Industrie & Ingénierie",
    "agriculture":          "Industrie & Ingénierie",
    "automobile":           "Industrie & Ingénierie",
    "aéronautique":         "Industrie & Ingénierie",
    "production":           "Industrie & Ingénierie",
    "métallurgie":          "Industrie & Ingénierie",
    "mécanique":            "Industrie & Ingénierie",
    "électricité":          "Industrie & Ingénierie",
    "bâtiment":             "Industrie & Ingénierie",
    "génie civil":          "Industrie & Ingénierie",

    # Commerce & Marketing
    "commerce":             "Commerce & Marketing",
    "marketing":            "Commerce & Marketing",
    "grande distribution":  "Commerce & Marketing",
    "vente et distribution": "Commerce & Marketing",
    "communication":        "Commerce & Marketing",
    "publicité":            "Commerce & Marketing",
    "commercial":           "Commerce & Marketing",
    "distribution":         "Commerce & Marketing",

    # HR & Admin
    "ressources humaines":  "RH & Administration",
    "rh":                   "RH & Administration",
    "administration":       "RH & Administration",
    "secrétariat":          "RH & Administration",
    "juridique":            "RH & Administration",
    "droit":                "RH & Administration",
    "assistanat":           "RH & Administration",

    # Health
    "santé":                "Santé",
    "médical":              "Santé",
    "pharmacie":            "Santé",
    "médecin":              "Santé",

    # Call Center / BPO
    "centre d'appels":      "Centre d'Appels / BPO",
    "call center":          "Centre d'Appels / BPO",
    "bpo":                  "Centre d'Appels / BPO",
    "relation client":      "Centre d'Appels / BPO",

    # Education
    "enseignement":         "Éducation & Formation",
    "éducation":            "Éducation & Formation",
    "formation":            "Éducation & Formation",

    # Logistics
    "logistique":           "Logistique & Transport",
    "transport":            "Logistique & Transport",
    "supply chain":         "Logistique & Transport",
    "hôtellerie":           "Tourisme & Hôtellerie",
    "tourisme":             "Tourisme & Hôtellerie",
    "restauration":         "Tourisme & Hôtellerie",
}

def normalize_sector(raw: str) -> str:
    """
    Convert messy sector string to a clean business category.

    Examples:
      "Informatique / Electronique - Secteur Informatique" → "IT & Tech"
      "Secteur d´activité"                                  → "Non spécifié"
      "Banque / Assurance - Secteur Finance"                → "Finance & Banque"
    """
    if not isinstance(raw, str) or not raw or raw == "N/A":
        return "Non spécifié"

    # Generic label with no real value
    if re.match(r"^secteur\s+d[´'`]activit", raw, re.IGNORECASE):
        return "Non spécifié"

    key = _key(raw)
    for keyword, clean_name in SECTOR_MAP.items():
        if _has_word(keyword, key):
            return clean_name

    return "Autre"


# =============================================================================
# 3. CONTRACT TYPE NORMALIZATION
# =============================================================================

CONTRACT_MAP = {
    "cdi":      "CDI",
    "cdd":      "CDD",
    "stage":    "Stage",
    "intérim":  "Intérim",
    "interim":  "Intérim",
    "freelance": "Freelance",
    "independant": "Freelance",
    "alternance": "Alternance",
}

def normalize_contract(raw: str) -> str:
    if not isinstance(raw, str) or not raw or raw == "N/A":
        return "Non spécifié"
    key = _key(raw)
    for keyword, clean in CONTRACT_MAP.items():
        if _has_word(keyword, key):
            return clean
    return "Autre"


# =============================================================================
# 4. SALARY PARSING
# Accepts "15 000 - 20 000 DH", "Entre 8000 et 12000 MAD", "15.000 dhs", "< 4 000 DH".
# =============================================================================

_THOUSANDS = re.compile(r"(?<!\d)(\d{1,3})[\s.,\u00a0\u202f](?=\d{3}(?!\d))")
_CURRENCY = re.compile(r"(?<![a-z])(?:dhs?|mad|dirhams?)(?![a-z])", re.IGNORECASE)


def parse_salary(raw: str):
    """
    Extract (low, high, mid) in MAD/month, or (None, None, None).
    Amounts must sit just before a currency, so other numbers in a sentence are ignored.
    """
    none = (None, None, None)
    if not isinstance(raw, str):
        return none
    text = _THOUSANDS.sub(r"\1", raw)
    currency = _CURRENCY.search(text)
    if not currency:
        return none
    before = text[max(0, currency.start() - 40):currency.start()]
    numbers = [int(n) for n in re.findall(r"(?<!\d)\d{4,6}(?!\d)", before)]
    numbers = [n for n in numbers if 1000 <= n <= 200000][-2:]
    if not numbers:
        return none
    low, high = min(numbers), max(numbers)
    if low == high and re.search(r"(?:<|moins de)\s*\d+\s*$", before, re.IGNORECASE):
        return None, high, float(high)      # "< 4 000 DH": only an upper bound
    return low, high, (low + high) / 2


def label_salary_bucket(mid) -> str:
    if pd.isna(mid):
        return "Non communiqué"
    if mid < 6000:
        return "Bas"
    elif mid <= 15000:
        return "Moyen"
    else:
        return "Élevé"


# =============================================================================
# 5. DESCRIPTION CLEANING
# Raw descriptions contain HTML artifacts, repeated whitespace, pipe separators
# from our scraper, and sometimes binary garbage.
# =============================================================================

def clean_description(raw: str) -> str:
    """
    Clean raw description text for NLP processing.

    Steps:
      1. Remove HTML tags (in case any slipped through)
      2. Normalize our " | " block separators to newlines
      3. Collapse whitespace
      4. Strip leading/trailing junk
    """
    if not isinstance(raw, str) or not raw or raw == "N/A":
        return ""

    text = redact_contacts(raw)
    text = re.sub(r'<[^>]+>', ' ', text)           # remove HTML tags
    text = re.sub(r'\|', '\n', text)               # pipe → newline
    text = re.sub(r'[^\w\s\-\.,;:()\'\"/\n+#’&%\[\]]', ' ', text)  # keep useful punctuation
    text = re.sub(r'[ \t]+', ' ', text)            # collapse spaces
    text = re.sub(r'\n{3,}', '\n\n', text)         # max 2 consecutive newlines
    text = text.strip()

    return text


# =============================================================================
# COMPANY NAMES
# Rekrute often hides the employer, and the scraper then picks up the first words of
# the intro ("Présent depuis 1997 au Maroc"). Those are not names.
# =============================================================================

_NOT_A_NAME = re.compile(
    r"^(?:n/a|present|avec|acteur|actrice|situe|fort|fondee?|creee?|nee?|au coeur|au cœur|c'est|"
    r"partenaire|riche|die|base|pionnier|redonner|joining|rejoindre|rattache|engage|la|pour|"
    r"what|inaugurated|l'expert|depuis|leader|specialis\w*|nous|notre|vous)(?![\w])", re.IGNORECASE)
_NAME_THEN_VERB = re.compile(
    r"\s+(?:is|propose|accompagne|developpe|développe|devient|a pour|est|recrute)\s.*$|\s+:\s.*$|\s*[–-]\s*$")


def clean_company(raw: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        return "Confidentiel"
    name = re.sub(r"\s+", " ", raw.replace("’", "'")).strip()
    name = _NAME_THEN_VERB.sub("", name)
    name = re.sub(r"'s$", "", name).strip(" .,–-")
    if not name or len(name) > 60 or _NOT_A_NAME.match(strip_accents(name)):
        return "Confidentiel"
    return name


# =============================================================================
# 6. MAIN CLEANING PIPELINE
# Applies all the above to a full DataFrame loaded from SQLite.
# =============================================================================

def clean_jobs_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all cleaning steps to a raw jobs DataFrame.
    Returns a new cleaned DataFrame — original is not modified.
    """
    logger.info(f"Starting cleaning on {len(df)} rows...")
    cleaned = df.copy()

    # Location — pass title as fallback for "1 poste(s)" values
    cleaned["location_clean"] = cleaned.apply(
        lambda row: normalize_location(row["location"], row.get("title", "")), axis=1
    )
    logger.info("✓ Locations normalized")

    # Sector
    cleaned["sector_clean"] = cleaned["sector"].apply(normalize_sector)
    logger.info("✓ Sectors normalized")

    # Contract
    cleaned["contract_clean"] = cleaned["contract_type"].apply(normalize_contract)
    logger.info("✓ Contract types normalized")

    # Salary
    salary_parsed = cleaned["salary"].apply(parse_salary)
    cleaned["salary_low"]    = salary_parsed.apply(lambda x: x[0])
    cleaned["salary_high"]   = salary_parsed.apply(lambda x: x[1])
    cleaned["salary_mid"]    = salary_parsed.apply(lambda x: x[2])
    cleaned["salary_bucket"] = cleaned["salary_mid"].apply(label_salary_bucket)
    logger.info(f"✓ Salaries parsed — {cleaned['salary_mid'].notna().sum()} with numeric values")

    cleaned["company"] = cleaned["company"].apply(clean_company)
    cleaned["description"] = cleaned["description"].apply(redact_contacts)

    # Description
    cleaned["description_clean"] = cleaned["description"].apply(clean_description)
    logger.info("✓ Descriptions cleaned")

    # Drop rows with no title or no URL (useless records)
    before = len(cleaned)
    cleaned = cleaned[cleaned["title"].notna() & (cleaned["title"] != "N/A")]
    cleaned = cleaned[cleaned["url"].notna()]
    logger.info(f"✓ Dropped {before - len(cleaned)} rows with missing title/URL")

    # Reset index
    cleaned = cleaned.reset_index(drop=True)
    logger.info(f"Cleaning complete — {len(cleaned)} clean records")

    return cleaned


def load_and_clean(db_path="jobs.db") -> pd.DataFrame:
    """
    One-liner to load from DB and return a cleaned DataFrame.
    This is what the NLP pipeline will call.
    """
    conn = sqlite3.connect(db_path)
    df   = pd.read_sql("SELECT * FROM jobs", conn)
    conn.close()

    return clean_jobs_dataframe(df)


def cleaning_report(df_raw: pd.DataFrame, df_clean: pd.DataFrame):
    """Print a before/after comparison."""
    print("\n" + "="*55)
    print("CLEANING REPORT")
    print("="*55)
    print(f"Rows before : {len(df_raw)}")
    print(f"Rows after  : {len(df_clean)}")
    print(f"\nLocation distribution (clean):")
    print(df_clean["location_clean"].value_counts().head(10).to_string())
    print(f"\nSector distribution (clean):")
    print(df_clean["sector_clean"].value_counts().to_string())
    print(f"\nContract types (clean):")
    print(df_clean["contract_clean"].value_counts().to_string())
    print(f"\nSalary buckets:")
    print(df_clean["salary_bucket"].value_counts().to_string())
    print("="*55 + "\n")


if __name__ == "__main__":
    import sqlite3

    conn    = sqlite3.connect("jobs.db")
    df_raw  = pd.read_sql("SELECT * FROM jobs", conn)
    conn.close()

    df_clean = clean_jobs_dataframe(df_raw)
    cleaning_report(df_raw, df_clean)

    # Save cleaned version to CSV for inspection
    df_clean.to_csv("jobs_cleaned.csv", index=False, encoding="utf-8-sig")
    logger.info("Saved to jobs_cleaned.csv")

    # Preview
    print(df_clean[["title", "location_clean", "sector_clean",
                     "contract_clean", "salary_bucket"]].head(15).to_string())
