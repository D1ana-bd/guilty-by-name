"""Neighbourhood-based complexity measures adapted to name screening.

The screening problem is seen as two classes in "name space": listed names (targets) and innocent
names. An innocent name surrounded by listed names is a *hard instance*: it sits in a region where
the two classes overlap, so any similarity threshold will tend to flag it.
"""

from collections import Counter

import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import JaroWinkler, Levenshtein
from sklearn.feature_extraction.text import TfidfVectorizer

from matchers import phonetic_key


def similarity_matrix(matcher: str, queries, pool):
    """Similarity of every query to every name in the pool (dense, float32)."""
    queries, pool = list(queries), list(pool)
    if matcher == "levenshtein":
        return process.cdist(queries, pool, scorer=Levenshtein.normalized_similarity,
                             dtype=np.float32, workers=-1)
    if matcher == "jaro_winkler":
        return process.cdist(queries, pool, scorer=JaroWinkler.normalized_similarity,
                             dtype=np.float32, workers=-1)
    if matcher == "phonetic":
        return process.cdist([phonetic_key(q) for q in queries], [phonetic_key(p) for p in pool],
                             scorer=Levenshtein.normalized_similarity, dtype=np.float32, workers=-1)
    if matcher == "ngram":
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3)).fit(pool)
        return (vec.transform(queries) @ vec.transform(pool).T).toarray().astype(np.float32)
    raise ValueError(matcher)


def kdn(matcher: str, innocent_names, listed_names, k: int = 10):
    """k-Disagreeing Neighbours for each innocent name.

    The pool contains the innocent names and the listed names. For each innocent name, kDN is the
    share of its k most similar names in the pool (excluding itself) that are listed names.
    0 = surrounded by other innocents (easy); 1 = surrounded by listed names (hard).
    """
    innocent_names, listed_names = list(innocent_names), list(listed_names)
    pool = innocent_names + listed_names
    is_listed = np.r_[np.zeros(len(innocent_names)), np.ones(len(listed_names))]
    out = np.empty(len(innocent_names))
    for start in range(0, len(innocent_names), 1000):
        sims = similarity_matrix(matcher, innocent_names[start:start + 1000], pool)
        rows = np.arange(sims.shape[0])
        sims[rows, start + rows] = -1                       # exclude the name itself
        nn = np.argpartition(-sims, k, axis=1)[:, :k]       # indices of the k most similar names
        out[start:start + 1000] = is_listed[nn].mean(axis=1)
    return out


def token_counts(names):
    """Frequency of each token across a list of names."""
    return Counter(t for n in names for t in n.split())


def token_commonness(name: str, counts: Counter) -> float:
    """Mean log-frequency (in the sanctions list) of the tokens of a name."""
    toks = name.split()
    return float(np.mean([np.log1p(counts.get(t, 0)) for t in toks])) if toks else 0.0