"""Run the settings chosen on the dev split once on the 48 test instances.

The untuned BM25, dense and hybrid are recomputed on the same machine, so the
comparison does not depend on numerical differences between machines. They are
also checked against results/per_instance.jsonl.

    python -m tuning.evaluate_test          # run and write the report
    python -m tuning.evaluate_test report   # rewrite the report from saved results
"""
import json
import sys
from pathlib import Path

from codeloc.data import load_instances, repo_path
from codeloc.evaluate import HEADLINE, KS, bootstrap_ci, is_test, score, table, values
from codeloc.index import load_index
from codeloc.retrieve import dense_scores, rank

from .methods import DEFAULT_BM25, BM25Query, fuse
from .tune import RESULTS

MAIN_RESULTS = Path(__file__).parent.parent / "results" / "per_instance.jsonl"
# hybrid_tuned_bm25 uses the tuned BM25 with the default fusion, to separate the two stages.
METHODS = ["bm25", "bm25_tuned", "dense", "hybrid", "hybrid_tuned_bm25", "hybrid_tuned"]
PAIRS = [("bm25_tuned", "bm25"), ("hybrid_tuned_bm25", "hybrid"), ("hybrid_tuned", "hybrid"),
         ("hybrid_tuned", "dense")]


def run(best):
    rows = []
    for instance in load_instances():
        index = load_index(repo_path(instance["repo"]), instance["base_commit"])
        issue = instance["issue"]
        bm25 = BM25Query(index.bm25, issue).scores(DEFAULT_BM25["k1"], DEFAULT_BM25["b"])
        tuned = best["bm25"]
        bm25_tuned = BM25Query(index.bm25, issue, tuned["strip_code"]).scores(tuned["k1"], tuned["b"])
        dense = dense_scores(index, issue)
        scores = {"bm25": bm25, "bm25_tuned": bm25_tuned, "dense": dense,
                  "hybrid": fuse(bm25, dense), "hybrid_tuned_bm25": fuse(bm25_tuned, dense),
                  "hybrid_tuned": fuse(bm25_tuned, dense, **best["fusion"])}
        for method, s in scores.items():
            ranked = [index.chunks[i] for i in rank(s)]
            for corpus in ("all", "no_tests"):
                if corpus == "no_tests":
                    ranked = [c for c in ranked if not is_test(c.path)]
                rows.append({"instance_id": instance["instance_id"], "repo": instance["repo"],
                             "method": method, "corpus": corpus, **score(ranked, instance)})
        print(instance["instance_id"], flush=True)
    return rows


def mismatches(rows):
    """Untuned rows whose metrics differ from the saved main results."""
    with open(MAIN_RESULTS) as f:
        saved = {(r["instance_id"], r["method"], r["corpus"]): r for r in map(json.loads, f)}
    found = []
    for r in rows:
        old = saved.get((r["instance_id"], r["method"], r["corpus"]))
        if old is not None and any(abs(old[k] - r[k]) > 1e-9 for k in old if k.startswith(("file_", "func_"))):
            found.append(f"{r['instance_id']} {r['method']} {r['corpus']}")
    return found


def report(rows, best):
    differ = mismatches(rows)
    check = ("The untuned bm25, dense and hybrid rows match results/per_instance.jsonl exactly."
             if not differ else
             f"{len(differ)} untuned rows differ from results/per_instance.jsonl, for example "
             f"{'; '.join(differ[:3])}. Different hardware or library versions can shift close "
             "rankings. The comparison below uses rows computed in this run only, so both sides "
             "come from the same environment.")
    out = ["# Tuned settings on the test instances",
           f"Settings chosen on the dev split (see dev_summary.md): BM25 {best['bm25']}, "
           f"fusion {best['fusion']}. Each was run once on the test instances.", check]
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
    (RESULTS / "test_summary.md").write_text("\n\n".join(out) + "\n")
    print(check)


def main():
    best = json.loads((RESULTS / "best_config.json").read_text())
    path = RESULTS / "test_per_instance.jsonl"
    if sys.argv[1:] == ["report"]:
        with open(path) as f:
            rows = [json.loads(line) for line in f]
    else:
        rows = run(best)
        with open(path, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    report(rows, best)


if __name__ == "__main__":
    main()
