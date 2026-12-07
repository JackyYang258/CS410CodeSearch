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
    from sentence_transformers import SentenceTransformer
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
    embeddings: np.ndarray


def load_index(repo, commit="HEAD"):
    """Load the index for a commit, building it on first use."""
    repo = Path(repo).resolve()
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", commit],
                            check=True, capture_output=True, text=True).stdout.strip()
    folder = CACHE / repo.name.removesuffix(".git") / commit
    if not (folder / "embeddings.npy").exists():
        folder.mkdir(parents=True, exist_ok=True)
        chunks = chunk_repo(repo, commit)
        texts = [chunk_text(c) for c in chunks]
        with open(folder / "chunks.jsonl", "w") as f:
            f.writelines(json.dumps(asdict(c)) + "\n" for c in chunks)
        with open(folder / "bm25.pkl", "wb") as f:
            pickle.dump(BM25Okapi([tokenize(t) for t in texts]), f)
        np.save(folder / "embeddings.npy", embed_chunks(texts, folder.parent))

    with open(folder / "bm25.pkl", "rb") as f:
        bm25 = pickle.load(f)
    return Index(read_chunks(folder), bm25, np.load(folder / "embeddings.npy"))
