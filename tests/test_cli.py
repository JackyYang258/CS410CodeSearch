"""Tests for building indexes without embeddings and for the CLI's error messages."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from codeloc import index as index_module
from codeloc import retrieve
from codeloc.index import CodelocError, load_index
from codeloc.retrieve import search

ROOT = Path(__file__).resolve().parent.parent

CODE = '''def parse_url(url):
    """Split a URL into its parts."""
    return url.split("/")


def send_request(session, url):
    return session.get(parse_url(url))


def retry(times):
    return [None] * times


def close(session):
    session.close()
'''


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A tiny git repository with one Python file, and an empty index cache."""
    path = tmp_path / "demo"
    path.mkdir()
    (path / "net.py").write_text(CODE)
    git = ["git", "-C", str(path), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    subprocess.run(git + ["add", "."], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "init"], check=True)
    monkeypatch.setattr(index_module, "CACHE", tmp_path / "cache")
    return path


def fake_embed(texts, **kwargs):
    """Stand-in for the embedding model: one fixed vector per text, length 1."""
    if isinstance(texts, str):
        return fake_embed([texts])[0]
    vectors = np.array([[len(t) % 7 + 1.0, t.count("url") + 1.0] for t in texts])
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def test_bm25_never_loads_the_model(repo, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("the embedding model was used")
    monkeypatch.setattr(index_module, "embed", fail)
    index = load_index(repo, dense=False)
    assert index.embeddings is None
    assert search(index, "cannot split a URL into parts", "bm25")[0].symbol == "parse_url"
    assert search(index, "`send_request` hangs", "identifier")[0].symbol == "send_request"


def test_embeddings_are_added_to_an_existing_index(repo, monkeypatch):
    monkeypatch.setattr(index_module, "embed", fake_embed)
    monkeypatch.setattr(retrieve, "embed", fake_embed)
    load_index(repo, dense=False)
    index = load_index(repo, dense=True)
    assert index.embeddings.shape == (len(index.chunks), 2)
    assert len(search(index, "parse_url fails", "hybrid")) == len(index.chunks)


def test_load_index_errors(repo, tmp_path):
    with pytest.raises(CodelocError, match="does not exist"):
        load_index(tmp_path / "missing")
    plain = tmp_path / "plain"
    plain.mkdir()
    with pytest.raises(CodelocError, match="not a git repository"):
        load_index(plain)
    with pytest.raises(CodelocError, match="not found"):
        load_index(repo, "no-such-tag")


@pytest.mark.parametrize("extra, message", [
    (["missing.txt"], "issue file missing.txt not found"),
    (["issue.txt", "--commit", "v9"], "commit 'v9' not found"),
    (["issue.txt", "--top", "0"], "--top must be at least 1"),
])
def test_cli_prints_one_line_errors(repo, extra, message):
    (repo.parent / "issue.txt").write_text("parse_url fails")
    result = subprocess.run([sys.executable, "-m", "codeloc", "search", str(repo)] + extra,
                            cwd=repo.parent, capture_output=True, text=True,
                            env=dict(os.environ, PYTHONPATH=str(ROOT)))
    assert result.returncode == 1
    assert "Traceback" not in result.stderr
    assert message in result.stderr
