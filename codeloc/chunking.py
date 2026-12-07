"""Split Python files into function, class and module-level chunks."""
import ast
import io
import subprocess
import tarfile
import warnings
from dataclasses import dataclass


@dataclass
class Chunk:
    path: str
    symbol: str      # e.g. "Session.request"; "" for module-level code
    kind: str        # function | class | module
    start: int
    end: int
    docstring: str
    text: str


def _definitions(node, prefix=""):
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield prefix + child.name, "function", child
        elif isinstance(child, ast.ClassDef):
            yield prefix + child.name, "class", child
            yield from _definitions(child, prefix + child.name + ".")
        elif isinstance(child, (ast.If, ast.Try, ast.With, ast.ExceptHandler)):
            yield from _definitions(child, prefix)


def chunk_file(path, source):
    """Return (chunks, owner), where owner[i] is the chunk that line i+1 belongs to.

    Every line belongs to its innermost definition, so a class chunk holds the
    class body without its methods, and the module chunk holds what is left.
    """
    lines = source.replace("\r\n", "\n").split("\n")
    chunks = [Chunk(path, "", "module", 1, len(lines), "", "")]
    owner = [0] * len(lines)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse("\n".join(lines))
    except (SyntaxError, ValueError):  # Python 2 files and broken test fixtures
        tree = ast.Module([], [])
    else:
        chunks[0].docstring = ast.get_docstring(tree) or ""

    for symbol, kind, node in _definitions(tree):
        start = min([node.lineno] + [d.lineno for d in node.decorator_list])
        owner[start - 1:node.end_lineno] = [len(chunks)] * (node.end_lineno - start + 1)
        chunks.append(Chunk(path, symbol, kind, start, node.end_lineno,
                            ast.get_docstring(node) or "", ""))

    owned = [[] for _ in chunks]
    for line, i in zip(lines, owner):
        owned[i].append(line)
    for chunk, text in zip(chunks, owned):
        chunk.text = "\n".join(text).strip("\n")
    return chunks, owner


def read_python_files(repo, commit):
    """Read every .py file at a commit straight from git, without a checkout."""
    tar = subprocess.run(["git", "-C", str(repo), "archive", commit],
                         check=True, capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(tar)) as archive:
        return {m.name: archive.extractfile(m).read().decode("utf-8-sig", "replace")
                for m in archive if m.isfile() and m.name.endswith(".py")}


def chunk_repo(repo, commit):
    files = read_python_files(repo, commit)
    return [c for path in sorted(files) for c in chunk_file(path, files[path])[0]
            if c.text.strip()]
