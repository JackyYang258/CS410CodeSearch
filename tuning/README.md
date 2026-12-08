# Parameter tuning

This folder tunes the parameters of `bm25` and `hybrid` that the main evaluation left at their defaults. It
covers the tuning items in [docs/PLAN.md](../docs/PLAN.md). The code here imports `codeloc` and does not change it.

## What is tuned

| Stage | Parameter | Values tried | Default |
| --- | --- | --- | --- |
| 1: BM25 | Fenced code blocks in the query | kept, stripped | kept |
| 1: BM25 | `k1` | 0.5, 0.9, 1.2, 1.5, 2.0 | 1.5 |
| 1: BM25 | `b` | 0.25, 0.5, 0.75, 1.0 | 0.75 |
| 2: fusion | RRF constant `k` | 10, 30, 60, 100 | 60 |
| 2: fusion | Dense weight | 0.3, 0.4, 0.5, 0.6, 0.7, 0.8 | 0.5 |

Stage 1 scores BM25 on its own and tries all 40 combinations. Stage 2 keeps the best BM25 setting and scores the
hybrid for all 24 combinations. Weighted fusion gives the dense ranking a weight `w` and BM25 a weight `1 - w`
in reciprocal rank fusion, so `w = 0.5` is the unweighted fusion of the main evaluation. Each stage picks the
setting with the highest mean file MRR on the dev set, and the default wins ties.

We select by file MRR because it uses the whole ranking, so it separates settings better than Recall@5 on a small
set. The choice of metric matters: selecting BM25 by File Recall@5 would pick `k1 = 0.9`, `b = 1.0` instead. The
values in the grid were fixed before any run and are centred on the defaults. The dense weights are the exception:
we tried three above 0.5 and two below, because the failure analysis of the main results suggested that BM25 pulls
good dense results down.

At the default settings, `methods.py` gives exactly the same scores as `codeloc.retrieve`. The tests check
this against `rank_bm25` and against `codeloc`'s hybrid.

## Dev set

Parameters are never chosen on the 48 test instances. The dev set comes from the `dev` split of
[`princeton-nlp/SWE-bench`](https://huggingface.co/datasets/princeton-nlp/SWE-bench), whose six repositories
(sqlfluff, pvlib-python, astroid, pydicom, marshmallow, pyvista) do not appear in the test set. Like SWE-bench
Lite, we keep instances whose reference patch edits a single Python file. That leaves 124, and two more are
dropped because their patch creates the file. The resulting 122 instances include all 23 of the SWE-bench Lite
dev split. Gold labels are derived with the same code as the test set.

## Results

Full tables are in [results/dev_summary.md](results/dev_summary.md) and
[results/test_summary.md](results/test_summary.md).

**Selected on the dev set:** BM25 with `k1 = 0.5`, `b = 0.5` and code blocks kept, and fusion with `k = 10` and a
dense weight of 0.8.

In Tables 1 and 2, "default" means the settings of the main evaluation. "Tuned BM25 + default fusion" uses the
selected BM25 with `k = 60` and weight 0.5.

**Table 1. Dev set** (122 instances, 120 for function metrics)

| Method | File R@5 | File MRR | Func R@10 | Func MRR |
| --- | --- | --- | --- | --- |
| bm25, default | 0.713 | 0.496 | 0.505 | 0.385 |
| bm25, tuned | 0.697 | 0.537 | 0.513 | 0.428 |
| dense | 0.770 | 0.605 | 0.512 | 0.393 |
| hybrid, default | 0.779 | 0.585 | 0.566 | 0.434 |
| hybrid, tuned BM25 + default fusion | 0.787 | 0.609 | 0.611 | 0.467 |
| hybrid, fully tuned | 0.787 | 0.634 | 0.553 | 0.433 |

On the dev set, the tuned BM25 gains 0.041 file MRR over the default and the fully tuned hybrid gains 0.049. These
numbers are in-sample: each tuned setting is the best of its grid on these same instances, so its gain is optimistic
by construction. Table 2 is the out-of-sample check. Stripping code blocks lowers file MRR in 14 of the 20 `k1` and
`b` settings, including the best one. The fusion grid is flat: all 24 settings fall between 0.600 and 0.634 file MRR.

**Table 2. Test set** (48 instances, 47 for function metrics)

| Method | File R@5 | File MRR | Func R@10 | Func MRR |
| --- | --- | --- | --- | --- |
| bm25, default | 0.583 | 0.412 | 0.390 | 0.183 |
| bm25, tuned | 0.562 | 0.374 | 0.472 | 0.177 |
| dense | 0.729 | 0.471 | 0.443 | 0.230 |
| hybrid, default | 0.750 | 0.511 | 0.539 | 0.275 |
| hybrid, tuned BM25 + default fusion | 0.771 | 0.545 | 0.571 | 0.301 |
| hybrid, fully tuned | 0.708 | 0.492 | 0.465 | 0.267 |

None of the dev gains carries over, and no tuned setting differs significantly from the default. Paired differences
in file MRR from the default, with 95% bootstrap intervals: the tuned BM25 alone -0.038 (-0.107 to +0.025), the tuned
BM25 inside the default fusion +0.034 (-0.009 to +0.081), and the fully tuned hybrid -0.019 (-0.071 to +0.038). The
fully tuned hybrid is slightly worse than the default on every metric. The main results therefore keep the defaults.

**Table 3. Does the dev ranking carry over?** Each row is one grid, and "settings tried" is the number of
parameter combinations in it (see [What is tuned](#what-is-tuned)). Within a grid, the settings are ranked by file
MRR on each set, 1 being the best. The table gives the Spearman correlation between the dev and test rankings, and
the ranks of two settings: the one chosen on dev, which ranks first there by definition, and the default. Every
setting is scored on both sets in [results/grid_comparison.md](results/grid_comparison.md) and
[results/fusion_default_bm25.md](results/fusion_default_bm25.md). The test numbers were not used to choose anything.

| Grid | Settings tried | Spearman, dev vs test | Dev choice: rank on dev | Dev choice: rank on test | Default: rank on dev | Default: rank on test |
| --- | --- | --- | --- | --- | --- | --- |
| BM25 alone | 40 | 0.50 | 1 | 24 | 23 | 5 |
| Fusion, tuned BM25 | 24 | -0.39 | 1 | 22 | 21 | 1 |
| Fusion, default BM25 | 24 | 0.59 | 1 | 19 | 15 | 12 |

In all three grids the setting chosen on dev falls to the lower half on test, below the default. The defaults rank
23rd, 21st and 15th on dev but 5th, 1st and 12th on test.

**Fusion with the default BM25.** Stage 2 fixed BM25 at the tuned setting, so the last row of Table 3 repeats the
fusion grid with the default BM25. Its `k = 60`, weight 0.5 cell reproduces the main hybrid exactly. A dense weight of
0.3 is the worst in every row on both sets, so BM25 should not get the larger share. On dev, file MRR mostly rises
with the dense weight and peaks at 0.7 or 0.8 in every row. On test it peaks at 0.6 to 0.7 for `k` of 30 or more, at
0.542 against 0.511 for the default. So giving dense somewhat more weight than BM25 helped on both sets, while the
extreme settings dev prefers did not carry over. The best weight also depends on the BM25 setting: with the tuned
BM25 the test optimum is 0.5. These test optima were found by looking at the test set, and the gaps amount to one
or two of the 48 issues.

When we recomputed the untuned methods, pytest-5413 ranked its gold function one place lower than in
`results/per_instance.jsonl`: 974th instead of 973rd for BM25, and 185th instead of 184th for hybrid. The
unchanged `codeloc` code gives the same ranks on our machine (Python 3.14, Apple M5 Pro), so the shift comes from
the environment and not from the tuning code. All other rows match exactly.

## Discussion

**Where the defaults come from.** The BM25 defaults come from the Okapi experiments at TREC, which used news and
government documents [1]. A standard textbook recommends `k1` between 1.2 and 2.0 and `b = 0.75` [2]. Lucene uses
`k1 = 1.2`, and `rank_bm25` uses 1.5. The RRF constant `k = 60` was fixed in a pilot study, and the authors found
that results do not depend much on it [3]. A dense weight of 0.5 is plain unweighted fusion. None of these
values was chosen for code, but all of them were chosen to work well across many collections.

**Why tuning did not help.** The search space is flat. The 24 fusion settings fall within 0.034 file MRR on dev.
On a flat surface, the setting that wins on 122 dev instances is partly chosen by noise, and the dev
repositories are not the test repositories. The two stages also interact: with the default BM25 the best test
weight is 0.6 to 0.7, and with the tuned BM25 it is 0.5. Tuning BM25 first and the fusion second cannot capture this.

**What holds on both sets.** Three patterns agree on dev and test. We noticed them after seeing the results,
so they are observations rather than planned tests:

- Keeping the code blocks in the BM25 query is better. Stripping them lowers file MRR in 14 of the 20 `k1` and
  `b` settings on dev and in 18 of 20 on test. It lowers Function Recall@10 in all 20 settings on test, from
  0.437 to 0.274 on average. Code in an issue names the functions involved, and BM25 uses those names.
- `b` carries over and `k1` does not. The two best settings on both sets use `b = 0.5`, but they differ in `k1`.
  The best setting on dev, `k1 = 0.5` with `b = 0.5`, ranks 24th of 40 on test. The best on test, `k1 = 1.5` with
  `b = 0.5`, ranks 7th on dev. The tuned BM25 does worse on test because of its `k1`, not its `b`.
- BM25 should not get the larger share of the fusion. With the default BM25, a dense weight of 0.3 is the worst
  in every row on both sets.

**What this means for the main results.** The defaults are a sound choice for this task, and the main results
do not depend on lucky parameters. A larger and more varied tuning set, or a joint search over both stages,
might find settings that do carry over. With 48 test instances, a gain smaller than about two issues
cannot be told apart from noise.

[1] S. E. Robertson, S. Walker, S. Jones, M. Hancock-Beaulieu and M. Gatford. Okapi at TREC-3. TREC 1994.
[2] C. D. Manning, P. Raghavan and H. Schütze. *Introduction to Information Retrieval*, section 11.4.3. Cambridge
University Press, 2008.
[3] G. V. Cormack, C. L. A. Clarke and S. Büttcher. Reciprocal rank fusion outperforms Condorcet and individual
rank learning methods. SIGIR 2009.

## Running

From the repository root:

```bash
python -m tuning.prepare_dev     # clone the 6 dev repositories, write tuning/dev_instances.jsonl
python -m tuning.tune            # grid search, write tuning/results/dev_summary.md and best_config.json
python -m tuning.evaluate_test   # run the chosen settings once on the test set, write test_summary.md
python -m tuning.grid_on_test    # score every setting on the test set too, write grid_comparison.md
python -m tuning.fusion_default_bm25   # the fusion grid with the default BM25, write fusion_default_bm25.md
python -m pytest tests tuning/tests
```

`evaluate_test` needs the five test repositories in `data/repos/`, which `python -m codeloc prepare` clones. Both
scripts reuse the index cache in `cache/`, so the embeddings are computed only once per repository and commit.
Add `report` to `tune` or `evaluate_test` to rebuild its report from the saved per-instance results.

## Files

| File | What it does |
| --- | --- |
| `prepare_dev.py` | Builds the dev set and its gold labels |
| `methods.py` | BM25 with adjustable `k1`, `b` and code-block stripping, and weighted fusion |
| `tune.py` | The two-stage grid search on the dev set |
| `evaluate_test.py` | Compares the chosen and default settings on the test set, with a paired bootstrap. `hybrid_tuned_bm25` combines the tuned BM25 with the default fusion, which separates the effect of the two stages |
| `fusion_default_bm25.py` | Runs the fusion grid with the default BM25 on both sets. This is analysis only |
| `grid_on_test.py` | Scores every setting on the test set next to its dev score. This is analysis only and does not change the selection |
| `dev_instances.jsonl` | The 122 dev instances |
| `results/` | Per-instance scores, summaries and `best_config.json` |
