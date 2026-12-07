"""Score every method on every instance and compare methods with a paired bootstrap."""
import json
import re
from pathlib import Path

import numpy as np

from .data import load_instances, repo_path
from .index import load_index
from .retrieve import METHODS, identifiers, search

RESULTS = Path(__file__).parent.parent / "results"
KS = [1, 3, 5, 10, 20]
PAIRS = [("hybrid", "bm25"), ("hybrid", "dense"), ("hybrid", "identifier"),
         ("bm25", "identifier"), ("dense", "identifier"), ("bm25", "dense")]
HEADLINE = ["file_recall@5", "file_mrr", "func_recall@10", "func_mrr"]


def is_test(path):
    *folders, name = path.split("/")
    return (bool({"test", "tests", "testing"} & set(folders))
            or re.fullmatch(r"test_.*|.*_test\.py|tests?\.py|conftest\.py", name) is not None)


def metrics(ranked, gold, prefix):
    """Recall@k and reciprocal rank of a list of unique items."""
    position = {item: i for i, item in enumerate(ranked, 1)}
    ranks = [position.get(g, np.inf) for g in gold]
    scores = {f"{prefix}_recall@{k}": float(np.mean([r <= k for r in ranks])) for k in KS}
    scores[f"{prefix}_mrr"] = 1 / min(ranks)
    return scores


def score(chunks, instance):
    """A file ranks at its best chunk. Module-level chunks do not count as functions."""
    files = list(dict.fromkeys(c.path for c in chunks))
    result = metrics(files, instance["gold_files"], "file")
    if instance["gold_functions"]:
        functions = list(dict.fromkeys((c.path, c.symbol) for c in chunks if c.symbol))
        result |= metrics(functions, map(tuple, instance["gold_functions"]), "func")
    return result


def names_gold(instance):
    """Whether the issue names the gold file or a gold function in a code-like way."""
    gold = {Path(p).stem for p in instance["gold_files"]}
    gold |= {symbol.rpartition(".")[2] for _, symbol in instance["gold_functions"]}
    return bool(gold & identifiers(instance["issue"]))


def run():
    rows = []
    for instance in load_instances():
        index = load_index(repo_path(instance["repo"]), instance["base_commit"])
        for method in METHODS:
            ranked = search(index, instance["issue"], method)
            for corpus in ("all", "no_tests"):
                if corpus == "no_tests":
                    ranked = [c for c in ranked if not is_test(c.path)]
                rows.append({"instance_id": instance["instance_id"], "repo": instance["repo"],
                             "method": method, "corpus": corpus,
                             "names_gold": names_gold(instance), **score(ranked, instance)})
        print(instance["instance_id"], flush=True)
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "per_instance.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def values(rows, method, metric, **where):
    return np.array([r[metric] for r in rows if r["method"] == method and metric in r
                     and all(r[k] == v for k, v in where.items())])


def bootstrap_ci(x, samples=10000, seed=0):
    """95% percentile interval for the mean of x, resampling instances."""
    picks = np.random.default_rng(seed).integers(len(x), size=(samples, len(x)))
    return np.percentile(x[picks].mean(axis=1), [2.5, 97.5])


def table(header, body):
    lines = [header, ["---"] * len(header)] + body
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines)


def report():
    """Write results/summary.md and the recall figure from per_instance.jsonl."""
    with open(RESULTS / "per_instance.jsonl") as f:
        rows = [json.loads(line) for line in f]
    out = ["# Results"]

    for corpus, title in (("all", "All Python files"), ("no_tests", "Test files removed")):
        for prefix, level in (("file", "File"), ("func", "Function")):
            cols = [f"{prefix}_recall@{k}" for k in KS] + [f"{prefix}_mrr"]
            n = len(values(rows, "bm25", cols[0], corpus=corpus))
            out += [f"## {title}: {level} level (n={n})",
                    table(["method"] + [f"R@{k}" for k in KS] + ["MRR"],
                          [[m] + [f"{values(rows, m, c, corpus=corpus).mean():.3f}" for c in cols]
                           for m in METHODS])]

        body = []
        for a, b in PAIRS:
            cells = [f"{a} - {b}"]
            for metric in HEADLINE:
                diff = values(rows, a, metric, corpus=corpus) - values(rows, b, metric, corpus=corpus)
                low, high = bootstrap_ci(diff)
                star = " *" if low > 0 or high < 0 else ""
                cells.append(f"{diff.mean():+.3f} [{low:+.3f}, {high:+.3f}]{star}")
            body.append(cells)
        out += [f"## {title}: paired differences, 95% bootstrap CI (* excludes 0)",
                table(["pair"] + HEADLINE, body)]

    groups = [(r, {"repo": r}) for r in dict.fromkeys(r["repo"] for r in rows)]
    groups += [("issue names gold file or function", {"names_gold": True}),
               ("issue does not name it", {"names_gold": False})]
    body = [[name, len(values(rows, "bm25", "file_mrr", corpus="all", **where))]
            + [f"{values(rows, m, 'file_recall@5', corpus='all', **where).mean():.2f}" for m in METHODS]
            for name, where in groups]
    out += ["## File Recall@5 by group, all Python files", table(["group", "n", *METHODS], body)]
    (RESULTS / "summary.md").write_text("\n\n".join(out) + "\n")
    plot(rows)


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    styles = {"identifier": ("#257de0", "o"), "bm25": ("#f47230", "s"),
              "dense": ("#00b894", "^"), "hybrid": ("#f2a600", "D")}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, prefix, title in zip(axes, ("file", "func"), ("File Recall@k", "Function Recall@k")):
        for method, (color, marker) in styles.items():
            ax.plot(range(len(KS)),
                    [values(rows, method, f"{prefix}_recall@{k}", corpus="all").mean() for k in KS],
                    color=color, marker=marker, markersize=7, linewidth=2, label=method)
        ax.set(title=title, xlabel="k", xticks=range(len(KS)), xticklabels=KS, ylim=(0, 1))
        ax.grid(axis="y", color="#e5e5e5")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("mean recall")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / "recall_at_k.png", dpi=160)
