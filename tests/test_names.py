"""Basic tests for src/names.py. Run from the repository root with: pytest"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from names import (normalise, to_given_surname, extract_nationality, nationality_to_group,
                   russian_patronymic, russian_surname, build_name_pools, generate_innocents)

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def test_to_given_surname():
    assert to_given_surname("TULTAEV, Peter Nikolayevich") == "Peter Nikolayevich TULTAEV"
    assert to_given_surname("CIMEX") == "CIMEX"


def test_normalise_removes_accents_punctuation_and_titles():
    assert normalise("José García") == "jose garcia"
    assert normalise("Ayman AL-ZAWAHIRI") == "ayman al zawahiri"
    assert normalise("Dr. Ayman") == "ayman"
    assert normalise("'Abd al-Rahman AL-NU'AYMI") == "abd al rahman al nuaymi"


def test_extract_nationality_ignores_alternative_nationality():
    remarks = "DOB 1970; nationality Russia; alt. nationality Ukraine; Gender Male."
    assert extract_nationality(remarks) == "Russia"
    assert extract_nationality("DOB 1970; POB Egypt.") is None


def test_nationality_to_group():
    assert nationality_to_group("Iraq") == "Arabic"
    assert nationality_to_group("Mexico") == "Hispanic"
    assert nationality_to_group("Burma") == "Other"
    assert nationality_to_group(None) == "Unknown"
    assert nationality_to_group(float("nan")) == "Unknown"


def test_russian_name_rules():
    assert russian_patronymic("Ivan", female=False) == "Ivanovich"
    assert russian_patronymic("Sergey", female=True) == "Sergeyevna"
    assert russian_surname("Ivanov", female=True) == "Ivanova"
    assert russian_surname("Ivanov", female=False) == "Ivanov"


def test_generate_innocents_is_reproducible_and_balanced():
    pools = build_name_pools(pd.read_csv(RAW / "common-forenames-by-country.csv"),
                             pd.read_csv(RAW / "common-surnames-by-country.csv"))
    a = generate_innocents(pools, n_per_group=50, seed=0)
    b = generate_innocents(pools, n_per_group=50, seed=0)
    assert a.equals(b)                                   # same seed -> same names
    assert a.groupby("group").size().eq(50).all()        # same size for every group
    assert not a.duplicated(["group", "name"]).any()     # no duplicates within a group