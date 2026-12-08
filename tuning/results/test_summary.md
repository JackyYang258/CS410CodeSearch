# Tuned settings on the test instances

Settings chosen on the dev split (see dev_summary.md): BM25 {'strip_code': False, 'k1': 0.5, 'b': 0.5}, fusion {'rrf_k': 10, 'dense_weight': 0.8}. Each was run once on the test instances.

2 untuned rows differ from results/per_instance.jsonl, for example pytest-dev__pytest-5413 bm25 all; pytest-dev__pytest-5413 hybrid all. Different hardware or library versions can shift close rankings. The comparison below uses rows computed in this run only, so both sides come from the same environment.

## All Python files: File level (n=48)

| method | R@1 | R@3 | R@5 | R@10 | R@20 | MRR |
| --- | --- | --- | --- | --- | --- | --- |
| bm25 | 0.250 | 0.479 | 0.583 | 0.812 | 0.833 | 0.412 |
| bm25_tuned | 0.208 | 0.438 | 0.562 | 0.750 | 0.833 | 0.374 |
| dense | 0.292 | 0.562 | 0.729 | 0.875 | 0.917 | 0.471 |
| hybrid | 0.333 | 0.646 | 0.750 | 0.812 | 0.896 | 0.511 |
| hybrid_tuned_bm25 | 0.375 | 0.646 | 0.771 | 0.833 | 0.896 | 0.545 |
| hybrid_tuned | 0.333 | 0.604 | 0.708 | 0.896 | 0.938 | 0.492 |

## All Python files: Function level (n=47)

| method | R@1 | R@3 | R@5 | R@10 | R@20 | MRR |
| --- | --- | --- | --- | --- | --- | --- |
| bm25 | 0.064 | 0.220 | 0.316 | 0.390 | 0.550 | 0.183 |
| bm25_tuned | 0.043 | 0.191 | 0.294 | 0.472 | 0.613 | 0.177 |
| dense | 0.096 | 0.294 | 0.369 | 0.443 | 0.550 | 0.230 |
| hybrid | 0.113 | 0.294 | 0.465 | 0.539 | 0.624 | 0.275 |
| hybrid_tuned_bm25 | 0.124 | 0.369 | 0.465 | 0.571 | 0.645 | 0.301 |
| hybrid_tuned | 0.138 | 0.305 | 0.369 | 0.465 | 0.599 | 0.267 |

## All Python files: paired differences, 95% bootstrap CI (* excludes 0)

| pair | file_recall@5 | file_mrr | func_recall@10 | func_mrr |
| --- | --- | --- | --- | --- |
| bm25_tuned - bm25 | -0.021 [-0.104, +0.062] | -0.038 [-0.107, +0.025] | +0.082 [-0.025, +0.191] | -0.006 [-0.073, +0.059] |
| hybrid_tuned_bm25 - hybrid | +0.021 [-0.042, +0.083] | +0.034 [-0.009, +0.081] | +0.032 [-0.021, +0.106] | +0.026 [-0.025, +0.079] |
| hybrid_tuned - hybrid | -0.042 [-0.167, +0.062] | -0.019 [-0.071, +0.038] | -0.074 [-0.181, +0.021] | -0.008 [-0.073, +0.061] |
| hybrid_tuned - dense | -0.021 [-0.062, +0.000] | +0.021 [-0.007, +0.056] | +0.021 [+0.000, +0.064] | +0.037 [+0.011, +0.071] * |

## Test files removed: File level (n=48)

| method | R@1 | R@3 | R@5 | R@10 | R@20 | MRR |
| --- | --- | --- | --- | --- | --- | --- |
| bm25 | 0.271 | 0.625 | 0.729 | 0.833 | 0.917 | 0.472 |
| bm25_tuned | 0.250 | 0.500 | 0.646 | 0.833 | 0.938 | 0.424 |
| dense | 0.417 | 0.708 | 0.750 | 0.917 | 0.958 | 0.575 |
| hybrid | 0.438 | 0.708 | 0.812 | 0.917 | 0.979 | 0.608 |
| hybrid_tuned_bm25 | 0.458 | 0.729 | 0.771 | 0.896 | 0.958 | 0.614 |
| hybrid_tuned | 0.417 | 0.708 | 0.750 | 0.938 | 0.979 | 0.578 |

## Test files removed: Function level (n=47)

| method | R@1 | R@3 | R@5 | R@10 | R@20 | MRR |
| --- | --- | --- | --- | --- | --- | --- |
| bm25 | 0.085 | 0.220 | 0.394 | 0.539 | 0.613 | 0.220 |
| bm25_tuned | 0.064 | 0.213 | 0.323 | 0.571 | 0.645 | 0.202 |
| dense | 0.138 | 0.348 | 0.422 | 0.482 | 0.681 | 0.286 |
| hybrid | 0.177 | 0.408 | 0.528 | 0.571 | 0.699 | 0.346 |
| hybrid_tuned_bm25 | 0.167 | 0.411 | 0.521 | 0.645 | 0.709 | 0.348 |
| hybrid_tuned | 0.167 | 0.379 | 0.429 | 0.525 | 0.713 | 0.317 |

## Test files removed: paired differences, 95% bootstrap CI (* excludes 0)

| pair | file_recall@5 | file_mrr | func_recall@10 | func_mrr |
| --- | --- | --- | --- | --- |
| bm25_tuned - bm25 | -0.083 [-0.188, +0.021] | -0.048 [-0.118, +0.019] | +0.032 [-0.085, +0.149] | -0.018 [-0.083, +0.043] |
| hybrid_tuned_bm25 - hybrid | -0.042 [-0.104, +0.000] | +0.006 [-0.041, +0.055] | +0.074 [+0.000, +0.170] | +0.002 [-0.053, +0.058] |
| hybrid_tuned - hybrid | -0.062 [-0.188, +0.062] | -0.030 [-0.075, +0.014] | -0.046 [-0.149, +0.043] | -0.029 [-0.106, +0.046] |
| hybrid_tuned - dense | +0.000 [+0.000, +0.000] | +0.003 [-0.028, +0.035] | +0.043 [+0.000, +0.106] | +0.031 [+0.004, +0.065] * |
