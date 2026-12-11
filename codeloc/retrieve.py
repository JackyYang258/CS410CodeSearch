"""Retrieval methods. Each one scores every chunk of an index against an issue."""
import keyword
import re
from collections import Counter

import numpy as np

from .index import QUERY_PREFIX, embed, tokenize

RRF_K = 60


def identifiers(issue):
    """Names in an issue that look like code: what a developer would grep for."""
    issue = re.sub(r"https?://\S+", " ", issue)
    names = set(re.findall(r"\w+(?=\()", issue))
    for span in re.findall(r"`([^`\n]+)`", issue) + re.findall(r"\w+(?:\.\w+)+", issue):
        names.update(re.findall(r"\w+", span))
    names.update(w for w in re.findall(r"\w+", issue)
                 if "_" in w.strip("_") or re.search(r"[a-z][A-Z]", w))
    return {n for n in names
            if len(n) > 2 and not n[0].isdigit() and not keyword.iskeyword(n)}


def identifier_scores(index, issue):
    """Distinct names matched, plus one per name the chunk defines. Ties go to more matches."""
    names = identifiers(issue)
    if not names:
        return np.zeros(len(index.chunks))
    pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(names))) + r")\b")
    scores = []
    for chunk in index.chunks:
        hits = Counter(pattern.findall(chunk.text))
        total = sum(hits.values())
        defines = chunk.symbol.rpartition(".")[2] in names
        scores.append(len(hits) + defines + total / (total + 1))
    return np.array(scores)


def bm25_scores(index, issue):
    return index.bm25.get_scores(tokenize(issue))


def dense_scores(index, issue):
    if index.embeddings is None:
        raise ValueError("this index was loaded with dense=False")
    return index.embeddings @ embed(QUERY_PREFIX + issue)


def rank(scores):
    return np.argsort(-scores, kind="stable")


def hybrid_scores(index, issue):
    """Reciprocal rank fusion of BM25 and dense."""
    fused = np.zeros(len(index.chunks))
    for scores in (bm25_scores(index, issue), dense_scores(index, issue)):
        fused[rank(scores)] += 1 / (RRF_K + np.arange(1, len(fused) + 1))
    return fused


METHODS = {"identifier": identifier_scores, "bm25": bm25_scores,
           "dense": dense_scores, "hybrid": hybrid_scores}

# Methods that need the embedding index (and so the embedding model)
DENSE_METHODS = {"dense", "hybrid"}


def search(index, issue, method="hybrid"):
    """Return the chunks of an index, best first."""
    return [index.chunks[i] for i in rank(METHODS[method](index, issue))]
