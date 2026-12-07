import numpy as np

from codeloc.chunking import chunk_file
from codeloc.data import gold_functions, parse_patch
from codeloc.evaluate import bootstrap_ci, is_test, metrics
from codeloc.index import tokenize
from codeloc.retrieve import identifiers

SOURCE = '''import os

class Session:
    """Holds state."""
    timeout = 3

    @property
    def url(self):
        return self._url

    def send(self, request):
        return request

def helper():
    def inner():
        pass
    return inner
'''


def make_patch(body, header="@@ -11,2 +11,3 @@"):
    return f"diff --git a/s.py b/s.py\n--- a/s.py\n+++ b/s.py\n{header}\n{body}"


def gold(patch):
    return gold_functions("s.py", SOURCE, parse_patch(patch)["s.py"])


def test_chunks():
    chunks, _ = chunk_file("s.py", SOURCE)
    assert [(c.symbol, c.kind, c.start, c.end) for c in chunks] == [
        ("", "module", 1, 18), ("Session", "class", 3, 12), ("Session.url", "function", 7, 9),
        ("Session.send", "function", 11, 12), ("helper", "function", 14, 17)]
    assert "timeout" in chunks[1].text and "def send" not in chunks[1].text
    assert chunks[0].text == "import os"
    assert chunks[1].docstring == "Holds state."


def test_unparsable_file_is_one_chunk():
    chunks, _ = chunk_file("old.py", "print 'python 2'\n")
    assert [c.kind for c in chunks] == ["module"]


def test_gold_line_appended_to_function():
    assert gold(make_patch(
        "     def send(self, request):\n         return request\n+        # end\n+        x = 1\n"
    )) == ["Session.send"]


def test_gold_new_method_counts_as_class_edit():
    assert gold(make_patch(
        "         return request\n \n+    pass\n+\n def helper():\n", "@@ -12,3 +12,5 @@"
    )) == ["Session"]
    assert gold(make_patch(
        "         return request\n+\n+    def close(self):\n+        pass\n \n", "@@ -12,2 +12,5 @@"
    )) == ["Session"]


def test_gold_module_level_edit_has_no_function():
    assert gold(make_patch("-import os\n+import sys\n \n", "@@ -1,2 +1,2 @@")) == []


def test_gold_with_wrong_line_numbers():
    assert gold(make_patch(
        "     def send(self, request):\n-        return request\n+        return 1\n",
        "@@ -2,2 +2,2 @@")) == ["Session.send"]


def test_tokenize():
    assert tokenize("HTTPAdapter.get_url") == ["httpadapter", "http", "adapter", "get_url", "get", "url"]


def test_identifiers():
    issue = "Calling `resolve` on MyClass.run_all() fails, see https://x.io/some_page for details"
    assert identifiers(issue) == {"resolve", "MyClass", "run_all"}


def test_metrics():
    m = metrics(["a", "b", "c", "d"], ["b", "d"], "file")
    assert (m["file_recall@1"], m["file_recall@3"], m["file_recall@5"]) == (0, 0.5, 1)
    assert m["file_mrr"] == 0.5


def test_bootstrap():
    low, high = bootstrap_ci(np.array([0.0, 1.0] * 50))
    assert low < 0.5 < high
    assert list(bootstrap_ci(np.ones(10))) == [1, 1]


def test_is_test():
    assert is_test("testing/python/raises.py") and is_test("pkg/tests/util.py") and is_test("test_requests.py")
    assert not is_test("src/_pytest/python.py") and not is_test("sphinx/domains/std.py")
