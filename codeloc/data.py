"""Build data/instances.jsonl: issues, base commits and gold labels."""
import json
import re
import subprocess
from pathlib import Path

from .chunking import chunk_file

DATA = Path(__file__).parent.parent / "data"
REPOS = ["psf/requests", "pydata/xarray", "mwaskom/seaborn",
         "pytest-dev/pytest", "sphinx-doc/sphinx"]


def repo_path(repo):
    return DATA / "repos" / (repo.split("/")[1] + ".git")


def parse_patch(patch):
    """Return {path: [(old_start, hunk_lines), ...]} for Python files that exist at base."""
    files = {}
    for part in re.split(r"^diff --git .*\n", patch, flags=re.M)[1:]:
        old = re.search(r"^--- (?:a/)?(.*)$", part, re.M)
        if old is None or not old[1].endswith(".py"):
            continue
        pieces = re.split(r"^@@ -(\d+)(?:,\d+)? \+\d+(?:,\d+)? @@.*\n", part, flags=re.M)
        files[old[1]] = [(int(start), body.split("\n"))
                         for start, body in zip(pieces[1::2], pieces[2::2])]
    return files


def locate(old, start, body):
    """Find where a hunk applies. Some SWE-bench line numbers are off, so match the context."""
    block = [line[1:] for line in body if line[:1] in (" ", "-")]
    matches = [i for i in range(len(old)) if old[i:i + len(block)] == block]
    return min(matches, key=lambda i: abs(i - (start - 1)))


def apply_hunks(source, hunks):
    """Return (new_source, removed old line numbers, added new line numbers)."""
    old = source.replace("\r\n", "\n").split("\n")
    new, removed, added, pos = [], [], [], 0
    for start, body in hunks:
        at = locate(old, start, body)
        new += old[pos:at]
        pos = at
        for line in body:
            if line.startswith("+"):
                new.append(line[1:])
                if line[1:].strip():
                    added.append(len(new))
            elif line.startswith("-"):
                pos += 1
                if line[1:].strip():
                    removed.append(pos)
            elif line.startswith(" "):
                new.append(old[pos])
                pos += 1
    return "\n".join(new + old[pos:]), removed, added


def gold_functions(path, source, hunks):
    """Functions and classes at the base commit that the patch edits.

    Removed lines are located in the old file and added lines in the new file. A
    definition that the patch creates counts as an edit to the class around it.
    """
    new_source, removed, added = apply_hunks(source, hunks)
    old_chunks, old_owner = chunk_file(path, source)
    new_chunks, new_owner = chunk_file(path, new_source)
    existing = {c.symbol for c in old_chunks}
    touched = {old_chunks[old_owner[i - 1]].symbol for i in removed}
    for i in added:
        symbol = new_chunks[new_owner[i - 1]].symbol
        while symbol not in existing:
            symbol = symbol.rpartition(".")[0]
        touched.add(symbol)
    return sorted(touched - {""})


def prepare():
    from datasets import load_dataset

    (DATA / "repos").mkdir(parents=True, exist_ok=True)
    for repo in REPOS:
        if not repo_path(repo).exists():
            subprocess.run(["git", "clone", "--bare", f"https://github.com/{repo}.git",
                            str(repo_path(repo))], check=True)

    with open(DATA / "instances.jsonl", "w") as out:
        for row in load_dataset("princeton-nlp/SWE-bench_Lite", split="test"):
            if row["repo"] not in REPOS:
                continue
            files, functions = [], []
            for path, hunks in parse_patch(row["patch"]).items():
                source = subprocess.run(
                    ["git", "-C", str(repo_path(row["repo"])), "show", f"{row['base_commit']}:{path}"],
                    check=True, capture_output=True).stdout.decode("utf-8-sig")
                files.append(path)
                functions += [[path, s] for s in gold_functions(path, source, hunks)]
            out.write(json.dumps({
                "instance_id": row["instance_id"], "repo": row["repo"],
                "base_commit": row["base_commit"], "issue": row["problem_statement"],
                "gold_files": files, "gold_functions": functions}) + "\n")


def load_instances():
    with open(DATA / "instances.jsonl") as f:
        return [json.loads(line) for line in f]
