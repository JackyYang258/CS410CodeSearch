"""Build tuning/dev_instances.jsonl from the SWE-bench dev split.

The dev split uses six repositories that do not appear in the test instances, so
tuning on it never looks at the evaluation set. Like SWE-bench Lite, we keep only
instances whose reference patch edits a single Python file.
"""
import json
import re
import subprocess
from pathlib import Path

from codeloc.data import REPOS, gold_functions, parse_patch, repo_path

DEV = Path(__file__).parent / "dev_instances.jsonl"


def single_python_file(patch):
    files = re.findall(r"^diff --git a/(\S+)", patch, re.M)
    return len(files) == 1 and files[0].endswith(".py")


def prepare():
    from datasets import load_dataset

    rows = [r for r in load_dataset("princeton-nlp/SWE-bench", split="dev")
            if single_python_file(r["patch"])]
    repos = sorted({r["repo"] for r in rows})
    assert not set(repos) & set(REPOS), "dev repositories must not overlap the test set"
    for repo in repos:
        if not repo_path(repo).exists():
            subprocess.run(["git", "clone", "--bare", f"https://github.com/{repo}.git",
                            str(repo_path(repo))], check=True)

    written = 0
    with open(DEV, "w") as out:
        for row in rows:
            files = parse_patch(row["patch"])
            if not files:  # the patch creates a new file, so nothing exists to find
                print("skip", row["instance_id"], "(new file)")
                continue
            (path, hunks), = files.items()
            try:
                source = subprocess.run(
                    ["git", "-C", str(repo_path(row["repo"])), "show", f"{row['base_commit']}:{path}"],
                    check=True, capture_output=True).stdout.decode("utf-8-sig")
                functions = gold_functions(path, source, hunks)
            except (subprocess.CalledProcessError, ValueError) as error:
                print("skip", row["instance_id"], f"({type(error).__name__})")
                continue
            out.write(json.dumps({
                "instance_id": row["instance_id"], "repo": row["repo"],
                "base_commit": row["base_commit"], "issue": row["problem_statement"],
                "gold_files": [path], "gold_functions": [[path, s] for s in functions]}) + "\n")
            written += 1
    print(f"wrote {written} of {len(rows)} single-file instances to {DEV}")


def load_dev():
    with open(DEV) as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    prepare()
