import pytest

from data_cleaning import (clean_company, clean_description, normalize_contract, normalize_location,
                           normalize_sector, parse_salary, redact_contacts)


@pytest.mark.parametrize("raw, expected", [
    ("Commercial / Vente / Export - Secteur Automobile / Motos", "Industrie & Ingénierie"),
    ("Commercial / Vente / Export - Secteur Autres services", "Commerce & Marketing"),   # "ia" in commercial
    ("Santé / Social (métiers de) - Secteur Pharmacie / Santé", "Santé"),                # "ia" in social
    ("Méthodes / Process / Industrialisation - Secteur Autres Industries", "Industrie & Ingénierie"),
    ("Informatique / Electronique - Secteur Informatique", "IT & Tech"),
    ("IA et data", "IT & Tech"),
    ("Hôtellerie / Restauration", "Tourisme & Hôtellerie"),
    ("Secteur d´activité", "Non spécifié"),
    (None, "Non spécifié"),
])
def test_sector(raw, expected):
    assert normalize_sector(raw) == expected


@pytest.mark.parametrize("raw, title, expected", [
    ("Casablanca et région - Maroc", "", "Casablanca"),
    ("Rabat-Salé-Kénitra", "", "Rabat"),
    ("1 poste(s) - Maroc", "Technicien | Rabat (Maroc)", "Rabat"),
    ("International", "", "International"),
    ("Tout le Maroc - Maroc", "", "Tout le Maroc"),
    (None, "", "Non spécifié"),
])
def test_location(raw, title, expected):
    assert normalize_location(raw, title) == expected


@pytest.mark.parametrize("raw, low, high", [
    ("15 000 - 20 000 DH", 15000, 20000),
    ("15\u202f000 - 20\u00a0000 MAD", 15000, 20000),
    ("Entre 8000 et 12000 MAD", 8000, 12000),
    ("6.000 dhs", 6000, 6000),
    ("15000DH", 15000, 15000),
    ("< 4 000 DH", None, 4000),
    ("Créée en 1996, salaire attractif", None, None),
    ("Entreprise de 2000 salariés", None, None),
    (None, None, None),
])
def test_salary(raw, low, high):
    assert parse_salary(raw)[:2] == (low, high)


def test_company():
    assert clean_company("Présent depuis 1997 au Maroc") == "Confidentiel"
    assert clean_company("Fondée en 1992") == "Confidentiel"
    assert clean_company("YAZAKI’s") == "YAZAKI"
    assert clean_company("Capgemini Engineering") == "Capgemini Engineering"


def test_contract():
    assert normalize_contract("Contrat CDI") == "CDI"
    assert normalize_contract(None) == "Non spécifié"


def test_contacts_are_hidden():
    out = redact_contacts("CV à jane.doe@example.com ou 06 12 34 56 78 / +212 6 12 34 56 78, 2 000 postes")
    assert "@" not in out and "34" not in out and "2 000 postes" in out


def test_description_keeps_cpp():
    assert "C++ et C#" in clean_description("<p>C++ et C#</p>")
