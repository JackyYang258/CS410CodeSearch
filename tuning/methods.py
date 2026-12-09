"""BM25 and hybrid retrieval with adjustable parameters.

At the default settings these reproduce codeloc.retrieve exactly, so the tuned
and untuned runs differ only in the parameters.
"""
import re
from collections import Counter

import numpy as np

from codeloc.index import tokenize
from codeloc.retrieve import RRF_K, rank

DEFAULT_BM25 = {"strip_code": False, "k1": 1.5, "b": 0.75}   # rank_bm25 defaults
DEFAULT_FUSION = {"rrf_k": RRF_K, "dense_weight": 0.5}        # equal weights


def strip_code_blocks(issue):
    """Remove fenced code blocks. An unclosed fence runs to the end of the issue.

    If nothing searchable is left, the issue is returned unchanged.
    """
    stripped = re.sub(r"```.*?(?:```|\Z)", " ", issue, flags=re.S)
    return stripped if tokenize(stripped) else issue


class BM25Query:
    """One query against one BM25 index, rescored cheaply for any k1 and b.

    The term frequencies of the query terms are collected once. scores() then
    repeats the arithmetic of rank_bm25.BM25Okapi.get_scores in the same order,
    so the result is identical to setting k1 and b on the index and calling it.
    """

    def __init__(self, bm25, issue, strip_code=False):
        tokens = tokenize(strip_code_blocks(issue) if strip_code else issue)
        # Terms with no idf add exactly zero in rank_bm25, so they are skipped.
        self.tokens = [t for t in tokens if bm25.idf.get(t)]
        self.idf = {t: bm25.idf[t] for t in self.tokens}
        terms = {t: i for i, t in enumerate(dict.fromkeys(self.tokens))}
        self.term_row = terms
        self.tf = np.zeros((len(terms), bm25.corpus_size))
        for d, freqs in enumerate(bm25.doc_freqs):
            for t in terms.keys() & freqs.keys():
                self.tf[terms[t], d] = freqs[t]
        self.doc_len = np.array(bm25.doc_len)
        self.avgdl = bm25.avgdl

    def scores(self, k1, b):
        score = np.zeros(self.tf.shape[1])
        for q in self.tokens:
            q_freq = self.tf[self.term_row[q]]
            score += self.idf[q] * (q_freq * (k1 + 1) /
                                    (q_freq + k1 * (1 - b + b * self.doc_len / self.avgdl)))
        return score


def fuse(bm25_scores, dense_scores, rrf_k=RRF_K, dense_weight=0.5):
    """Weighted reciprocal rank fusion. Weight 0.5 ranks exactly like codeloc's hybrid."""
    ranks = 1 / (rrf_k + np.arange(1, len(bm25_scores) + 1))
    fused = np.zeros(len(bm25_scores))
    fused[rank(bm25_scores)] += (1 - dense_weight) * ranks
    fused[rank(dense_scores)] += dense_weight * ranks
    return fused
