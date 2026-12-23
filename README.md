# Guilty by Name? Auditing Bias in Sanctions Screening Algorithms

Individual assignment for **Artificial Intelligence and Society** (Master's in Artificial Intelligence, FCUP/FEUP, 2026/2027).

## Overview

Banks screen customer names against international sanctions lists using fuzzy name matching. Since names from non-Latin alphabets can be transliterated in many ways (Mohammed, Muhammad, Mohamed...), these systems may flag innocent people more often depending on the origin of their name.

This project investigates:

- **RQ1:** Do common name matching algorithms produce different false positive rates across name origins?
- **RQ2:** Why do these disparities happen (sanctions list composition, neighbourhood density, name characteristics)?
- **RQ3:** Can simple mitigations (transliteration normalisation, group-specific thresholds) reduce disparities, and at what cost?

## Data

| Source | Description | Snapshot date |
|---|---|---|
| [OFAC SDN List](https://sanctionslist.ofac.treas.gov/Home/static/sdn.html) | `SDN.CSV` (primary names) and `ALT.CSV` (aliases) | YYYY-MM-DD |
| [popular-names-by-country-dataset](https://github.com/sigpwned/popular-names-by-country-dataset) | Common forenames and surnames by country (CC0) | YYYY-MM-DD |

Raw files are stored in `data/raw/` exactly as downloaded, to ensure reproducibility (the OFAC list is updated frequently).

## Repository structure

```
data/
  raw/          # original downloaded files
  processed/    # cleaned datasets used in the experiments
notebooks/      # one notebook per phase (data, RQ1, RQ2, RQ3)
src/            # reusable functions (matchers, metrics, name generation)
results/
  figures/
  tables/
```

## How to reproduce

Requirements: Python 3.12

```bash
pip install -r requirements.txt
```

Then run the notebooks in order:

1. `notebooks/01_data_preparation.ipynb`
2. `notebooks/02_rq1_disparities.ipynb`
3. `notebooks/03_rq2_explanations.ipynb`
4. `notebooks/04_rq3_mitigation.ipynb`

## Author

Diana Dória (202603319)