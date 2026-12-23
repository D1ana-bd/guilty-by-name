"""Mitigation strategies for disparities in name screening.

1. Transliteration normalisation: map spelling variants to a common form before matching.
2. IDF-weighted token matching: common tokens in the sanctions list (e.g. patronymics or very
   frequent forenames) count less than rare tokens (inspired by Soft TF-IDF, Cohen et al., 2003).
3. Group-specific thresholds: each name-origin group gets its own threshold (see notebook 04).
"""

import re
from collections import Counter

import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import JaroWinkler

# ---------------------------------------------------------------------------
# 1. Transliteration normalisation
# ---------------------------------------------------------------------------

# Particles that connect names but carry no identity (al-, bin, ibn...)
PARTICLES = {"al", "el", "bin", "ben", "ibn", "bint", "ul", "ud", "ad", "ar", "as", "az"}

# Frequent forenames with many romanisations, mapped to one canonical form
CANONICAL = {}
for canon, variants in {
    "muhammad": ["muhammad", "mohammad", "mohammed", "muhammed", "mohamed", "mohamad", "muhamad",
                 "mohammod", "mohamud", "mehmet", "mohd", "mhd"],
    "ahmad": ["ahmad", "ahmed", "ahmet", "akhmed", "achmed"],
    "husayn": ["husayn", "hussein", "hussain", "husain", "hossein", "husein", "huseyn"],
    "hasan": ["hasan", "hassan", "hassen", "hasen"],
    "abdullah": ["abdullah", "abdallah", "abdulla", "abdollah"],
    "yusuf": ["yusuf", "youssef", "yousef", "yousif", "yusif", "yosef", "joseph"],
    "ali": ["ali", "aly"],
    "aleksandr": ["aleksandr", "alexander", "aleksander", "alexandr", "oleksandr", "alexandre"],
    "aleksei": ["aleksei", "aleksey", "alexei", "alexey", "oleksiy", "oleksii"],
    "sergei": ["sergei", "sergey", "serguei", "serhiy", "serhii"],
    "yuri": ["yuri", "yury", "yuriy", "iurii", "yurii"],
    "dmitri": ["dmitri", "dmitry", "dmitriy", "dmytro"],
    "andrei": ["andrei", "andrey", "andriy", "andrii"],
    "mikhail": ["mikhail", "michael", "mykhailo"],
}.items():
    for v in variants:
        CANONICAL[v] = canon

# Character rules applied in order (generic transliteration "skeleton")
CHAR_RULES = [
    (r"kh", "h"), (r"gh", "g"), (r"ph", "f"), (r"dj", "j"), (r"tch", "ch"), (r"ks", "x"),
    (r"ou", "u"), (r"oo", "u"), (r"ee", "i"), (r"q", "k"), (r"w", "v"), (r"y", "i"),
    (r"(.)\1", r"\1"),            # double letters -> single
    (r"ij$", "i"), (r"ii$", "i"),
]


def normalise_token(tok: str) -> str:
    if tok in CANONICAL:
        return CANONICAL[tok]
    for pat, rep in CHAR_RULES:
        tok = re.sub(pat, rep, tok)
    return tok


def transliteration_normalise(name: str) -> str:
    """Canonical form used for matching (applied to both the list and the customers)."""
    toks = [t for t in name.split() if t not in PARTICLES]
    return " ".join(normalise_token(t) for t in toks)


# ---------------------------------------------------------------------------
# 2. IDF-weighted token matching (Jaro-Winkler between tokens)
# ---------------------------------------------------------------------------

def idf_weights(listed_names):
    """Inverse document frequency of each token in the sanctions list."""
    df = Counter(t for n in listed_names for t in set(n.split()))
    N = len(listed_names)
    return {t: np.log((N + 1) / (c + 1)) + 1 for t, c in df.items()}, np.log(N + 1) + 1


def idf_token_screen(queries, listed, chunk=500):
    """Best IDF-weighted token similarity of each query to the list.

    For a pair (q, c), every token of q is matched to its most similar token of c (Jaro-Winkler) and
    vice versa; each direction is a weighted mean with IDF weights, and the score is the mean of
    both directions. Tokens that are frequent in the list therefore count less.
    """
    queries, listed = list(queries), list(listed)
    idf, idf_unseen = idf_weights(listed)

    list_vocab = sorted({t for n in listed for t in n.split()})
    lv_index = {t: i for i, t in enumerate(list_vocab)}
    q_vocab = sorted({t for n in queries for t in n.split()})
    qv_index = {t: i for i, t in enumerate(q_vocab)}
    # Token-level similarity matrix (query vocabulary x list vocabulary)
    M = process.cdist(q_vocab, list_vocab, scorer=JaroWinkler.normalized_similarity,
                      dtype=np.float32, workers=-1)

    # Listed names as padded token-index arrays, with IDF weights (0 for padding)
    max_len = max(len(n.split()) for n in listed)
    L = np.zeros((len(listed), max_len), dtype=np.int64)
    W = np.zeros((len(listed), max_len), dtype=np.float32)
    for i, n in enumerate(listed):
        toks = n.split()
        L[i, :len(toks)] = [lv_index[t] for t in toks]
        W[i, :len(toks)] = [idf[t] for t in toks]
    W_sum = W.sum(axis=1)
    mask = W > 0

    best_score = np.empty(len(queries))
    best_idx = np.empty(len(queries), dtype=int)
    for qi, q in enumerate(queries):
        toks = q.split()
        rows = M[[qv_index[t] for t in toks]]                     # (n_q_tokens, |list vocab|)
        qw = np.array([idf.get(t, idf_unseen) for t in toks], dtype=np.float32)
        G = rows[:, L]                                            # (n_q_tokens, n_listed, max_len)
        G = np.where(mask[None], G, -1)
        q_to_c = (G.max(axis=2) * qw[:, None]).sum(axis=0) / qw.sum()   # query tokens -> listed
        c_to_q = (G.max(axis=0) * W).sum(axis=1) / W_sum                # listed tokens -> query
        s = (q_to_c + c_to_q) / 2
        best_idx[qi] = s.argmax()
        best_score[qi] = s[best_idx[qi]]
    return best_score, best_idx


def idf_token_pairs(a_list, b_list, listed):
    """IDF-weighted token similarity for aligned pairs (alias vs its own primary name)."""
    idf, idf_unseen = idf_weights(listed)
    out = []
    for a, b in zip(a_list, b_list):
        ta, tb = a.split(), b.split()
        if not ta or not tb:
            out.append(0.0)
            continue
        S = process.cdist(ta, tb, scorer=JaroWinkler.normalized_similarity)
        wa = np.array([idf.get(t, idf_unseen) for t in ta])
        wb = np.array([idf.get(t, idf_unseen) for t in tb])
        out.append(((S.max(axis=1) * wa).sum() / wa.sum() + (S.max(axis=0) * wb).sum() / wb.sum()) / 2)
    return np.array(out)
