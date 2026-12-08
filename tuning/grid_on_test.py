"""Score every setting of the grid on the test instances, next to its dev score.

This is an analysis of how well the dev ranking of settings carries over to the
test set. It does not change the selection, which uses the dev set only.

    python -m tuning.grid_on_test          # run the grid on the test set and write the report
    python -m tuning.grid_on_test report   # rewrite the report from saved results
"""
import json
import sys

import numpy as np

from codeloc.data import load_instances
from codeloc.evaluate import table

from .methods import DEFAULT_BM25, DEFAULT_FUSION
from .tune import BM25_GRID, FUSION_GRID, RESULTS, TARGET, mean, run_bm25, run_fusion, select

SHOWN = ["file_recall@5", "file_mrr", "func_recall@10", "func_mrr"]


def rankdata(x):
    """Ranks from 1 (highest), with ties given their average rank."""
    x = np.asarray(x)
    return np.array([np.sum(x > v) + (np.sum(x == v) + 1) / 2 for v in x])


def spearman(a, b):
    return np.corrcoef(rankdata(a), rankdata(b))[0, 1]


def comparison(dev, test, grid, keys, default, chosen):
    """One row per setting, sorted by dev score, with the dev and test metrics side by side."""
    dev_target = [mean(select(dev, c), TARGET) for c in grid]
    test_target = [mean(select(test, c), TARGET) for c in grid]
    dev_rank, test_rank = rankdata(dev_target), rankdata(test_target)
    body = []
    for i in np.argsort(dev_rank, kind="stable"):
        c = grid[i]
        mark = " ".join(m for m, hit in (("selected", c == chosen), ("default", c == default)) if hit)
        body.append([c[k] for k in keys]
                    + [f"{mean(select(dev, c), m):.3f}" for m in SHOWN]
                    + [f"{mean(select(test, c), m):.3f}" for m in SHOWN]
                    + [f"{dev_rank[i]:g}", f"{test_rank[i]:g}", mark])
    header = (keys + [f"dev {m}" for m in SHOWN] + [f"test {m}" for m in SHOWN]
              + [f"dev rank", f"test rank", ""])
    rho = spearman(dev_target, test_target)
    best_test = grid[int(np.argmax(test_target))]
    note = (f"Spearman correlation of {TARGET} between dev and test over the {len(grid)} settings: "
            f"{rho:.2f}. The best setting on the test set would have been {best_test}, with test "
            f"{TARGET} {max(test_target):.3f}.")
    return table(header, body), note


def main():
    best = json.loads((RESULTS / "best_config.json").read_text())
    with open(RESULTS / "dev_per_instance.jsonl") as f:
        dev = [json.loads(line) for line in f]
    path = RESULTS / "test_grid_per_instance.jsonl"
    if sys.argv[1:] == ["report"]:
        with open(path) as f:
            test = [json.loads(line) for line in f]
    else:
        instances = load_instances()
        test = run_bm25(instances) + run_fusion(instances, best["bm25"])
        with open(path, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in test)

    stage = lambda rows, s: [r for r in rows if r["stage"] == s and "reference" not in r]
    bm25_table, bm25_note = comparison(stage(dev, "bm25"), stage(test, "bm25"), BM25_GRID,
                                       ["strip_code", "k1", "b"], DEFAULT_BM25, best["bm25"])
    fusion_table, fusion_note = comparison(stage(dev, "fusion"), stage(test, "fusion"), FUSION_GRID,
                                           ["rrf_k", "dense_weight"], DEFAULT_FUSION, best["fusion"])
    out = ["# Every setting on the dev and test sets",
           "Settings were selected on the dev set only. The test columns show how each setting would "
           f"have done on the 48 test instances, all Python files included. Rows are sorted by dev "
           f"{TARGET}, and ranks are by {TARGET}, 1 being the best.",
           "## Stage 1: BM25 alone", bm25_note, bm25_table,
           f"## Stage 2: hybrid, with BM25 fixed at {best['bm25']}", fusion_note, fusion_table]
    (RESULTS / "grid_comparison.md").write_text("\n\n".join(out) + "\n")
    print(bm25_note, fusion_note, sep="\n")


if __name__ == "__main__":
    main()
