"""Grid search on the dev set.

Stage 1 tunes BM25 alone: code blocks kept or stripped in the query, k1 and b.
Stage 2 keeps the best BM25 and tunes the hybrid: the RRF constant and the dense weight.
Each stage picks the setting with the highest mean file MRR, and the default wins ties.

    python -m tuning.tune          # run both stages and write the report
    python -m tuning.tune report   # rewrite the report from saved results
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from codeloc.data import repo_path
from codeloc.evaluate import bootstrap_ci, score, table
from codeloc.index import load_index
from codeloc.retrieve import dense_scores, rank

from .methods import DEFAULT_BM25, DEFAULT_FUSION, BM25Query, fuse, strip_code_blocks
from .prepare_dev import load_dev

RESULTS = Path(__file__).parent / "results"
BM25_GRID = [{"strip_code": s, "k1": k1, "b": b} for s in (False, True)
             for k1 in (0.5, 0.9, 1.2, 1.5, 2.0) for b in (0.25, 0.5, 0.75, 1.0)]
FUSION_GRID = [{"rrf_k": k, "dense_weight": w} for k in (10, 30, 60, 100)
               for w in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)]
TARGET = "file_mrr"
SHOWN = ["file_recall@1", "file_recall@5", "file_recall@10", "file_mrr", "func_recall@10", "func_mrr"]
COMPARED = ["file_recall@5", "file_mrr", "func_recall@10", "func_mrr"]


def evaluate(index, scores, instance):
    return score([index.chunks[i] for i in rank(scores)], instance)


def run_bm25(instances):
    rows = []
    for n, instance in enumerate(instances, 1):
        index = load_index(repo_path(instance["repo"]), instance["base_commit"])
        queries = {s: BM25Query(index.bm25, instance["issue"], s) for s in (False, True)}
        for config in BM25_GRID:
            scores = queries[config["strip_code"]].scores(config["k1"], config["b"])
            rows.append({"instance_id": instance["instance_id"], "stage": "bm25", **config,
                         **evaluate(index, scores, instance)})
        print(f"bm25 {n}/{len(instances)} {instance['instance_id']}", flush=True)
    return rows


def run_fusion(instances, bm25_config):
    rows = []
    for n, instance in enumerate(instances, 1):
        index = load_index(repo_path(instance["repo"]), instance["base_commit"])
        bm25 = BM25Query(index.bm25, instance["issue"], bm25_config["strip_code"]).scores(
            bm25_config["k1"], bm25_config["b"])
        dense = dense_scores(index, instance["issue"])
        base = {"instance_id": instance["instance_id"], "stage": "fusion"}
        rows.append({**base, "reference": "dense only", **evaluate(index, dense, instance)})
        for config in FUSION_GRID:
            rows.append({**base, **config, **evaluate(index, fuse(bm25, dense, **config), instance)})
        print(f"fusion {n}/{len(instances)} {instance['instance_id']}", flush=True)
    return rows


def select(rows, config):
    """Rows of the given stage whose parameters equal config."""
    return [r for r in rows if all(r.get(k) == v for k, v in config.items())]


def mean(rows, metric):
    return np.mean([r[metric] for r in rows if metric in r])


def best(rows, grid, default):
    """The setting with the highest mean target. The default is checked first, so it wins ties."""
    candidates = [default] + [c for c in grid if c != default]
    return max(candidates, key=lambda c: mean(select(rows, c), TARGET))


def grid_table(rows, grid, keys, default, chosen):
    ordered = sorted(grid, key=lambda c: -mean(select(rows, c), TARGET))
    body = []
    for c in ordered:
        mark = " ".join(m for m, hit in (("selected", c == chosen), ("default", c == default)) if hit)
        body.append([c[k] for k in keys] + [f"{mean(select(rows, c), m):.3f}" for m in SHOWN] + [mark])
    return table(keys + SHOWN + [""], body)


def difference_table(rows, chosen, default):
    """Paired difference between the chosen setting and the default on the dev instances."""
    cells = []
    for metric in COMPARED:
        a = {r["instance_id"]: r[metric] for r in select(rows, chosen) if metric in r}
        b = {r["instance_id"]: r[metric] for r in select(rows, default) if metric in r}
        diff = np.array([a[i] - b[i] for i in a])
        low, high = bootstrap_ci(diff)
        star = " *" if low > 0 or high < 0 else ""
        cells.append(f"{diff.mean():+.3f} [{low:+.3f}, {high:+.3f}]{star}")
    return table(["selected - default"] + COMPARED, [["dev"] + cells])


def report(rows, instances):
    bm25_rows = [r for r in rows if r["stage"] == "bm25"]
    fusion_rows = [r for r in rows if r["stage"] == "fusion"]
    bm25_best = best(bm25_rows, BM25_GRID, DEFAULT_BM25)
    fusion_best = best([r for r in fusion_rows if "reference" not in r], FUSION_GRID, DEFAULT_FUSION)
    (RESULTS / "best_config.json").write_text(
        json.dumps({"bm25": bm25_best, "fusion": fusion_best}, indent=2) + "\n")

    repos = Counter(i["repo"] for i in instances)
    with_code = sum(strip_code_blocks(i["issue"]) != i["issue"] for i in instances)
    dense_only = select(fusion_rows, {"reference": "dense only"})
    out = [
        "# Tuning on the SWE-bench dev split",
        f"{len(instances)} instances whose patch edits one Python file, from repositories that are "
        "not in the test set: " + ", ".join(f"{r} ({n})" for r, n in repos.most_common()) + ". "
        f"{with_code} of the issues contain a fenced code block. Settings are ranked by mean "
        f"{TARGET}, and the default wins ties. Function metrics use the "
        f"{sum(bool(i['gold_functions']) for i in instances)} instances that have gold functions.",
        "## Stage 1: BM25",
        "`strip_code` removes fenced code blocks from the query. Scores are for BM25 alone.",
        grid_table(bm25_rows, BM25_GRID, ["strip_code", "k1", "b"], DEFAULT_BM25, bm25_best),
        "95% paired bootstrap interval over the dev instances (* excludes 0):",
        difference_table(bm25_rows, bm25_best, DEFAULT_BM25),
        "## Stage 2: fusion",
        f"BM25 uses the stage 1 setting {bm25_best}. `dense_weight` is the weight of the dense "
        "ranking in reciprocal rank fusion and BM25 gets the rest, so 0.5 is the unweighted fusion. "
        "Scores are for the hybrid.",
        grid_table(fusion_rows, FUSION_GRID, ["rrf_k", "dense_weight"], DEFAULT_FUSION, fusion_best),
        "For reference, dense alone: " + ", ".join(f"{m} {mean(dense_only, m):.3f}" for m in SHOWN) + ".",
        "95% paired bootstrap interval over the dev instances (* excludes 0):",
        difference_table(fusion_rows, fusion_best, DEFAULT_FUSION),
        "## Selected settings",
        f"BM25: {bm25_best}. Fusion: {fusion_best}. Saved in `best_config.json`.",
    ]
    (RESULTS / "dev_summary.md").write_text("\n\n".join(out) + "\n")
    print(f"selected bm25 {bm25_best}, fusion {fusion_best}")


def main():
    instances = load_dev()
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "dev_per_instance.jsonl"
    if sys.argv[1:] == ["report"]:
        with open(path) as f:
            rows = [json.loads(line) for line in f]
    else:
        rows = run_bm25(instances)
        bm25_best = best(rows, BM25_GRID, DEFAULT_BM25)
        rows += run_fusion(instances, bm25_best)
        with open(path, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    report(rows, instances)


if __name__ == "__main__":
    main()
