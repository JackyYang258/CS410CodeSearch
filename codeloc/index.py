"""BM25 and embedding indexes over the chunks of one commit, cached on disk."""
import json
import pickle
import re
import subprocess
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import Chunk, chunk_repo

CACHE = Path(__file__).parent.parent / "cache"
MODEL = "BAAI/bge-small-en"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class CodelocError(Exception):
    """An error caused by user input, shown as a one-line message by the CLI."""


def tokenize(text):
    """Lowercased identifiers plus their snake_case and camelCase parts."""
    tokens = []
    for word in re.findall(r"[A-Za-z_]\w+", text):
        tokens.append(word.lower())
        parts = re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", word)
        if len(parts) > 1:
            tokens += [p.lower() for p in parts]
    return tokens


@lru_cache(1)
def encoder():
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise CodelocError("the dense and hybrid methods need sentence-transformers: "
                           "run pip install -r requirements.txt, or use --method bm25") from None
    return SentenceTransformer(MODEL)


def embed(texts, **kwargs):
    return encoder().encode(texts, normalize_embeddings=True, **kwargs)


def chunk_text(chunk):
    return f"{chunk.path} {chunk.symbol}\n{chunk.text}"


def read_chunks(folder):
    with open(folder / "chunks.jsonl") as f:
        return [Chunk(**json.loads(line)) for line in f]


def embed_chunks(texts, repo_cache):
    """Embed texts, reusing vectors from other cached commits of the same repository."""
    known = {}
    for done in repo_cache.glob("*/embeddings.npy"):
        known.update(zip(map(chunk_text, read_chunks(done.parent)), np.load(done)))
    new = sorted(set(texts) - known.keys())
    if new:
        known.update(zip(new, embed(new, batch_size=64, show_progress_bar=True)))
    return np.stack([known[t] for t in texts])


@dataclass
class Index:
    chunks: list
    bm25: BM25Okapi
    embeddings: np.ndarray | None  # None when the index was loaded without embeddings


def resolve_commit(repo, commit):
    """Return the full hash of a commit, or raise CodelocError with a readable message."""
    if not repo.is_dir():
        raise CodelocError(f"{repo} does not exist or is not a directory")
    git = subprocess.run(["git", "-C", str(repo), "rev-parse", "--git-dir"],
                         capture_output=True, text=True)
    if git.returncode != 0:
        raise CodelocError(f"{repo} is not a git repository")
    found = subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", "--quiet",
                            f"{commit}^{{commit}}"], capture_output=True, text=True)
    if found.returncode != 0:
        raise CodelocError(f"commit '{commit}' not found in {repo}")
    return found.stdout.strip()


def load_index(repo, commit="HEAD", dense=True):
    """Load the index for a commit, building it on first use.

    The chunks and the BM25 index are built first. The embeddings are built only
    when dense=True, so BM25 and the identifier baseline never load the model.
    """
    repo = Path(repo).resolve()
    commit = resolve_commit(repo, commit)
    folder = CACHE / repo.name.removesuffix(".git") / commit
    if not (folder / "bm25.pkl").exists():
        folder.mkdir(parents=True, exist_ok=True)
        chunks = chunk_repo(repo, commit)
        with open(folder / "chunks.jsonl", "w") as f:
            f.writelines(json.dumps(asdict(c)) + "\n" for c in chunks)
        # Write the BM25 file last: its presence marks the chunks as complete
        with open(folder / "bm25.pkl", "wb") as f:
            pickle.dump(BM25Okapi([tokenize(chunk_text(c)) for c in chunks]), f)

    chunks = read_chunks(folder)
    embeddings = None
    if dense:
        if not (folder / "embeddings.npy").exists():
            texts = [chunk_text(c) for c in chunks]
            np.save(folder / "embeddings.npy", embed_chunks(texts, folder.parent))
        embeddings = np.load(folder / "embeddings.npy")

    with open(folder / "bm25.pkl", "rb") as f:
        bm25 = pickle.load(f)
    return Index(chunks, bm25, embeddings)
