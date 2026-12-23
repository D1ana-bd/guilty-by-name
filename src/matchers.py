"""Name matching algorithms used in sanctions screening.

Every matcher returns a similarity in [0, 1] (1 = identical). For screening, each query name is
compared with every name on the sanctions list and the highest similarity is kept: if it is above
the threshold, an alert is raised.
"""

import jellyfish
import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import JaroWinkler, Levenshtein
from sklearn.feature_extraction.text import TfidfVectorizer


def phonetic_key(name: str) -> str:
    """Metaphone code of each token, e.g. 'mohammed ali' -> 'MHMT AL'."""
    return " ".join(jellyfish.metaphone(t) for t in name.split())


# ---------------------------------------------------------------------------
# Pairwise similarity (one query vs one listed name)
# ---------------------------------------------------------------------------

def pair_similarity(matcher: str, a: str, b: str) -> float:
    if matcher == "levenshtein":
        return Levenshtein.normalized_similarity(a, b)
    if matcher == "jaro_winkler":
        return JaroWinkler.normalized_similarity(a, b)
    if matcher == "phonetic":
        return Levenshtein.normalized_similarity(phonetic_key(a), phonetic_key(b))
    if matcher == "ngram":
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3)).fit([a, b])
        m = vec.transform([a, b])
        return float(m[0].multiply(m[1]).sum())
    raise ValueError(matcher)


# ---------------------------------------------------------------------------
# Screening (many queries vs the whole list)
# ---------------------------------------------------------------------------

def _best_from_cdist(queries, listed, scorer, chunk=2000):
    best_score = np.empty(len(queries))
    best_idx = np.empty(len(queries), dtype=int)
    for start in range(0, len(queries), chunk):
        sims = process.cdist(queries[start:start + chunk], listed, scorer=scorer,
                             dtype=np.float32, workers=-1)
        best_idx[start:start + chunk] = sims.argmax(axis=1)
        best_score[start:start + chunk] = sims.max(axis=1)
    return best_score, best_idx


def screen(matcher: str, queries, listed):
    """For each query, the highest similarity to any listed name and the index of that name."""
    queries, listed = list(queries), list(listed)
    if matcher == "levenshtein":
        return _best_from_cdist(queries, listed, Levenshtein.normalized_similarity)
    if matcher == "jaro_winkler":
        return _best_from_cdist(queries, listed, JaroWinkler.normalized_similarity)
    if matcher == "phonetic":
        return _best_from_cdist([phonetic_key(q) for q in queries],
                                [phonetic_key(x) for x in listed],
                                Levenshtein.normalized_similarity)
    if matcher == "ngram":
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3)).fit(listed)
        L = vec.transform(listed).T.tocsc()
        Q = vec.transform(queries)
        best_score = np.empty(len(queries))
        best_idx = np.empty(len(queries), dtype=int)
        for start in range(0, len(queries), 2000):
            sims = (Q[start:start + 2000] @ L).toarray()
            best_idx[start:start + 2000] = sims.argmax(axis=1)
            best_score[start:start + 2000] = sims.max(axis=1)
        return best_score, best_idx
    raise ValueError(matcher)


def pairs_similarity(matcher: str, a_list, b_list):
    """Similarity of aligned pairs (a_i, b_i), e.g. alias vs its own primary name."""
    a_list, b_list = list(a_list), list(b_list)
    if matcher == "ngram":
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3)).fit(a_list + b_list)
        A, B = vec.transform(a_list), vec.transform(b_list)
        return np.asarray(A.multiply(B).sum(axis=1)).ravel()
    return np.array([pair_similarity(matcher, a, b) for a, b in zip(a_list, b_list)])


MATCHERS = ["levenshtein", "jaro_winkler", "phonetic", "ngram"]