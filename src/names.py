"""Name normalisation, OFAC parsing helpers and synthetic name generation."""

import re

import numpy as np
import pandas as pd
from unidecode import unidecode

# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

# Honorifics/titles that appear inside some OFAC names but are not part of the name itself.
TITLES = {"dr", "shaykh", "sheikh", "sheik", "shaikh", "mullah", "mulla", "haji", "hajji",
          "maulana", "maulvi", "mawlawi", "qari", "general", "colonel"}


def to_given_surname(name: str) -> str:
    """Convert OFAC format 'SURNAME, Given Names' into 'Given Names SURNAME'."""
    if not isinstance(name, str):
        return ""
    if "," in name:
        surname, given = name.split(",", 1)
        return f"{given.strip()} {surname.strip()}"
    return name.strip()


def normalise(name: str) -> str:
    """Lowercase, transliterate to ASCII, remove punctuation and titles, collapse spaces."""
    if not isinstance(name, str):
        return ""
    name = unidecode(name).lower()
    name = re.sub(r"[-‐_/.]", " ", name)        # hyphens, dots, slashes -> space
    name = re.sub(r"['`’]", "", name)             # apostrophes are dropped (al-nu'aymi -> al nuaymi)
    name = re.sub(r"[^a-z ]", " ", name)          # anything else non-alphabetic -> space
    tokens = [t for t in name.split() if t not in TITLES]
    return " ".join(tokens)


# ---------------------------------------------------------------------------
# OFAC helpers
# ---------------------------------------------------------------------------

SDN_COLS = ["ent_num", "name", "type", "program", "title", "call_sign", "vess_type",
            "tonnage", "grt", "vess_flag", "vess_owner", "remarks"]
ALT_COLS = ["ent_num", "alt_num", "alt_type", "alt_name", "alt_remarks"]


def load_ofac(sdn_path, alt_path):
    """Load SDN.CSV and ALT.CSV (no header; '-0-' means missing)."""
    na = ["-0-", "-0- "]
    sdn = pd.read_csv(sdn_path, header=None, names=SDN_COLS, na_values=na, dtype=str)
    alt = pd.read_csv(alt_path, header=None, names=ALT_COLS, na_values=na, dtype=str)
    sdn = sdn.dropna(subset=["ent_num"])
    alt = alt.dropna(subset=["ent_num"])
    for df in (sdn, alt):
        for c in df.columns:
            df[c] = df[c].str.strip()
    return sdn, alt


def extract_nationality(remarks: str):
    """First nationality (or citizenship) stated in the OFAC remarks field."""
    if not isinstance(remarks, str):
        return None
    for pattern in (r"(?<!alt\. )nationality ([^;.]+)", r"(?<!alt\. )citizen ([^;.]+)"):
        m = re.search(pattern, remarks)
        if m:
            return m.group(1).strip()
    return None


# Mapping of OFAC nationalities to the name-origin groups used in this study.
# Iran is kept separate (Persian) because no Persian surnames are available for the innocent set.
NATIONALITY_GROUP = {
    "Arabic": ["Iraq", "Lebanon", "Syria", "Yemen", "Saudi Arabia", "Egypt", "Palestinian",
               "Tunisia", "Sudan", "Jordan", "Kuwait", "Libya", "Algeria", "Morocco",
               "United Arab Emirates", "Qatar", "Bahrain", "Oman", "Mauritania"],
    "Russian": ["Russia", "Belarus", "Ukraine"],
    "Chinese": ["China", "Hong Kong", "Taiwan"],
    "Hispanic": ["Mexico", "Colombia", "Venezuela", "Nicaragua", "Guatemala", "Cuba", "Spain",
                 "Argentina", "Honduras", "El Salvador", "Panama", "Ecuador", "Peru", "Bolivia",
                 "Paraguay", "Dominican Republic", "Chile", "Costa Rica", "Uruguay"],
    "Portuguese": ["Portugal", "Brazil"],
    "English": ["United Kingdom", "United States", "Canada", "Australia", "Ireland", "New Zealand"],
    "Persian": ["Iran"],
}
COUNTRY_TO_GROUP = {c: g for g, cs in NATIONALITY_GROUP.items() for c in cs}


def nationality_to_group(nat):
    if not isinstance(nat, str):
        return "Unknown"
    return COUNTRY_TO_GROUP.get(nat, "Other")


# ---------------------------------------------------------------------------
# Synthetic innocent names
# ---------------------------------------------------------------------------

# Countries used as the source of names for each innocent group.
GROUP_COUNTRIES = {
    "Portuguese": ["PT"],
    "English": ["GB", "US"],
    "Hispanic": ["MX"],
    "Russian": ["RU"],
    "Chinese": ["CN"],
    "Arabic": ["EG", "SA", "JO", "IQ", "MA", "DZ", "AE", "KW", "LB", "SY", "YE", "TN", "OM",
               "QA", "BH", "LY", "PS"],
}


def _clean_list(series):
    return sorted({unidecode(str(x)).strip() for x in series.dropna() if str(x).strip()})


def russian_patronymic(father: str, female: bool) -> str:
    """Approximate Russian patronymic from the father's forename."""
    f = father
    if f.endswith(("iy", "y")):              # Sergey -> Sergeyevich / Sergeyevna
        base, m, w = f, "evich", "evna"
    elif f.endswith("i"):                    # Andrei -> Andreyevich / Andreyevna
        base, m, w = f[:-1] + "y", "evich", "evna"
    elif f.endswith(("a", "ya")):            # Ilya, Nikita -> Ilyich / Nikitich
        base, m, w = f[:-1], "ich", "ichna"
    else:                                    # Ivan -> Ivanovich / Ivanovna
        base, m, w = f, "ovich", "ovna"
    return base + (w if female else m)


def russian_surname(surname: str, female: bool) -> str:
    """Feminine form of Russian surnames (Ivanov -> Ivanova, Petrovskiy -> Petrovskaya)."""
    if not female:
        return surname
    if surname.endswith(("ov", "ev", "in", "yn")):
        return surname + "a"
    if surname.endswith(("skiy", "skii")):
        return surname[:-4] + "skaya"
    return surname


def build_name_pools(forenames: pd.DataFrame, surnames: pd.DataFrame) -> dict:
    """Forenames (by gender) and surnames for each group, romanised and ASCII-transliterated."""
    pools = {}
    for group, countries in GROUP_COUNTRIES.items():
        f = forenames[forenames["Country"].isin(countries)]
        s = surnames[surnames["Country"].isin(countries)]
        pools[group] = {
            "F": _clean_list(f.loc[f["Gender"] == "F", "Romanized Name"]),
            "M": _clean_list(f.loc[f["Gender"] == "M", "Romanized Name"]),
            "surnames": _clean_list(s["Romanized Name"]),
        }
    return pools


def generate_name(group: str, pools: dict, rng: np.random.Generator) -> str:
    """One synthetic full name following the typical naming structure of each group."""
    p = pools[group]
    female = rng.random() < 0.5
    given = rng.choice(p["F"] if female else p["M"])
    pick = lambda xs: xs[rng.integers(len(xs))]

    if group == "Arabic":
        # given name + father's name + grandfather's name (no surnames available in the source)
        return f"{given} {pick(p['M'])} {pick(p['M'])}"
    if group == "Russian":
        # given name + patronymic + (gendered) surname
        return f"{given} {russian_patronymic(pick(p['M']), female)} {russian_surname(pick(p['surnames']), female)}"
    if group in ("Hispanic", "Portuguese"):
        # given name + two surnames (paternal and maternal)
        s1, s2 = rng.choice(p["surnames"], size=2, replace=False)
        return f"{given} {s1} {s2}"
    # English and Chinese: given name + surname
    return f"{given} {pick(p['surnames'])}"


def generate_innocents(pools: dict, n_per_group: int, seed: int) -> pd.DataFrame:
    """n unique synthetic names per group (unique within the group)."""
    rng = np.random.default_rng(seed)
    rows = []
    for group in GROUP_COUNTRIES:
        names, attempts = set(), 0
        while len(names) < n_per_group and attempts < n_per_group * 50:
            names.add(generate_name(group, pools, rng))
            attempts += 1
        if len(names) < n_per_group:
            raise ValueError(f"Only {len(names)} unique names possible for {group}")
        rows += [{"seed": seed, "group": group, "name": n} for n in sorted(names)]
    df = pd.DataFrame(rows)
    df["name_norm"] = df["name"].map(normalise)
    return df