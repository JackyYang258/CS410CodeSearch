from types import SimpleNamespace

import numpy as np
from rank_bm25 import BM25Okapi

from codeloc.index import tokenize
from codeloc.retrieve import hybrid_scores, rank
from tuning.methods import BM25Query, fuse, strip_code_blocks

DOCS = ["def get_url(self): return self.url", "class HTTPAdapter: pass",
        "def send(request): get_url(request)", "timeout = 3", "url url url HTTPAdapter"]
ISSUE = "HTTPAdapter.get_url fails\n```python\nsend(request)\n```\nthe url is wrong, url again"


def test_strip_code_blocks():
    assert "send" not in strip_code_blocks(ISSUE) and "url is wrong" in strip_code_blocks(ISSUE)
    assert strip_code_blocks("bad\n```\nunclosed fence") == "bad\n "
    assert strip_code_blocks("```\nonly code\n```") == "```\nonly code\n```"


def test_bm25_query_matches_rank_bm25():
    for strip in (False, True):
        query = tokenize(strip_code_blocks(ISSUE) if strip else ISSUE)
        for k1, b in [(1.5, 0.75), (0.5, 0.25), (2.0, 1.0)]:
            bm25 = BM25Okapi([tokenize(d) for d in DOCS], k1=k1, b=b)
            fast = BM25Query(bm25, ISSUE, strip_code=strip).scores(k1, b)
            assert np.array_equal(fast, bm25.get_scores(query))


def test_equal_weight_fusion_matches_codeloc_hybrid(monkeypatch):
    bm25 = np.array([3.0, 0.0, 2.0, 2.0, 1.0])
    dense = np.array([0.1, 0.9, 0.5, 0.2, 0.3])
    index = SimpleNamespace(chunks=DOCS)
    monkeypatch.setattr("codeloc.retrieve.bm25_scores", lambda index, issue: bm25)
    monkeypatch.setattr("codeloc.retrieve.dense_scores", lambda index, issue: dense)
    assert list(rank(fuse(bm25, dense))) == list(rank(hybrid_scores(index, "")))
    assert list(rank(fuse(bm25, dense, dense_weight=1.0))) == list(rank(dense))
