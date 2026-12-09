"""The fusion grid with BM25 at its default settings, on the dev and test sets.

Stage 2 of tune.py fixed BM25 at the tuned setting. This runs the same 24 fusion
settings with the default BM25, so the effect of the fusion parameters can be seen
apart from the BM25 ones. It is analysis only and does not change best_config.json.

    python -m tuning.fusion_default_bm25          # run on both sets and write the report
    python -m tuning.fusion_default_bm25 report   # rewrite the report from saved results
"""
import json
import sys

from codeloc.data import load_instances
from codeloc.evaluate import table

from .grid_on_test import spearman
from .methods import DEFAULT_BM25, DEFAULT_FUSION
from .prepare_dev import load_dev
from .tune import FUSION_GRID, RESULTS, TARGET, best, mean, run_fusion, select

PATH = RESULTS / "fusion_default_bm25_per_instance.jsonl"
RRF_KS = sorted({c["rrf_k"] for c in FUSION_GRID})
WEIGHTS = sorted({c["dense_weight"] for c in FUSION_GRID})
SHOWN = ["file_recall@5", "file_mrr", "func_recall@10", "func_mrr"]


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def grid_rows(rows):
    return [r for r in rows if r["stage"] == "fusion" and "reference" not in r]


def pivot(rows):
    body = [[k] + [f"{mean(select(rows, {'rrf_k': k, 'dense_weight': w}), TARGET):.3f}" for w in WEIGHTS]
            for k in RRF_KS]
    return table(["rrf_k \\ dense_weight"] + WEIGHTS, body)


def summary(dev, test, label):
    """Dev choice against the default, both scored on test, plus the rank correlation."""
    chosen = best(dev, FUSION_GRID, DEFAULT_FUSION)
    body = [[name, f"{c['rrf_k']}, {c['dense_weight']}"]
            + [f"{mean(select(test, c), m):.3f}" for m in SHOWN]
            for name, c in (("best on dev", chosen), ("default", DEFAULT_FUSION))]
    rho = spearman([mean(select(dev, c), TARGET) for c in FUSION_GRID],
                   [mean(select(test, c), TARGET) for c in FUSION_GRID])
    return [f"With {label}, the Spearman correlation of {TARGET} between dev and test over the 24 "
            f"settings is {rho:.2f}. Test scores of the setting that dev would choose and of the default:",
            table(["setting", "rrf_k, dense_weight"] + [f"test {m}" for m in SHOWN], body)]


def check(test):
    """The default fusion with the default BM25 is codeloc's hybrid, so it must match test_per_instance."""
    saved = {r["instance_id"]: r for r in load(RESULTS / "test_per_instance.jsonl")
             if r["method"] == "hybrid" and r["corpus"] == "all"}
    differ = [r["instance_id"] for r in select(test, DEFAULT_FUSION)
              if any(abs(saved[r["instance_id"]][m] - r[m]) > 1e-9
                     for m in r if m.startswith(("file_", "func_")))]
    return ("The default setting matches the hybrid rows of test_per_instance.jsonl exactly."
            if not differ else f"{len(differ)} default rows differ from test_per_instance.jsonl: {differ}")


def main():
    if sys.argv[1:] == ["report"]:
        rows = load(PATH)
    else:
        rows = ([{"set": "dev", **r} for r in run_fusion(load_dev(), DEFAULT_BM25)]
                + [{"set": "test", **r} for r in run_fusion(load_instances(), DEFAULT_BM25)])
        with open(PATH, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)

    dev = grid_rows([r for r in rows if r["set"] == "dev"])
    test = grid_rows([r for r in rows if r["set"] == "test"])
    tuned_dev = grid_rows(load(RESULTS / "dev_per_instance.jsonl"))
    tuned_test = grid_rows(load(RESULTS / "test_grid_per_instance.jsonl"))
    tuned_bm25 = json.loads((RESULTS / "best_config.json").read_text())["bm25"]
    status = check(test)
    out = ["# Fusion settings with the default and the tuned BM25",
           f"Each table gives the mean {TARGET} of the hybrid for every fusion setting. The default BM25 "
           f"is {DEFAULT_BM25} and the tuned BM25 is {tuned_bm25}. With the default BM25, `rrf_k` 60 and "
           "weight 0.5 is the hybrid of the main results. This is analysis only, and nothing here was "
           "used to choose the settings in best_config.json.",
           status,
           "## Default BM25", "Dev (122 instances):", pivot(dev), "Test (48 instances):", pivot(test),
           *summary(dev, test, "the default BM25"),
           "## Tuned BM25 (stage 2 of tune.py)", "Dev (122 instances):", pivot(tuned_dev),
           "Test (48 instances):", pivot(tuned_test), *summary(tuned_dev, tuned_test, "the tuned BM25")]
    (RESULTS / "fusion_default_bm25.md").write_text("\n\n".join(out) + "\n")
    print(status)


if __name__ == "__main__":
    main()
