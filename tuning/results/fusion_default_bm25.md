# Fusion settings with the default and the tuned BM25

Each table gives the mean file_mrr of the hybrid for every fusion setting. The default BM25 is {'strip_code': False, 'k1': 1.5, 'b': 0.75} and the tuned BM25 is {'strip_code': False, 'k1': 0.5, 'b': 0.5}. With the default BM25, `rrf_k` 60 and weight 0.5 is the hybrid of the main results. This is analysis only, and nothing here was used to choose the settings in best_config.json.

The default setting matches the hybrid rows of test_per_instance.jsonl exactly.

## Default BM25

Dev (122 instances):

| rrf_k \ dense_weight | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 |
| --- | --- | --- | --- | --- | --- | --- |
| 10 | 0.570 | 0.582 | 0.600 | 0.602 | 0.611 | 0.619 |
| 30 | 0.574 | 0.578 | 0.589 | 0.597 | 0.606 | 0.601 |
| 60 | 0.568 | 0.577 | 0.585 | 0.591 | 0.595 | 0.598 |
| 100 | 0.567 | 0.577 | 0.583 | 0.590 | 0.590 | 0.592 |

Test (48 instances):

| rrf_k \ dense_weight | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 |
| --- | --- | --- | --- | --- | --- | --- |
| 10 | 0.452 | 0.493 | 0.526 | 0.514 | 0.501 | 0.493 |
| 30 | 0.480 | 0.503 | 0.509 | 0.542 | 0.530 | 0.522 |
| 60 | 0.480 | 0.508 | 0.511 | 0.524 | 0.542 | 0.517 |
| 100 | 0.478 | 0.507 | 0.509 | 0.522 | 0.535 | 0.521 |

With the default BM25, the Spearman correlation of file_mrr between dev and test over the 24 settings is 0.59. Test scores of the setting that dev would choose and of the default:

| setting | rrf_k, dense_weight | test file_recall@5 | test file_mrr | test func_recall@10 | test func_mrr |
| --- | --- | --- | --- | --- | --- |
| best on dev | 10, 0.8 | 0.729 | 0.493 | 0.475 | 0.267 |
| default | 60, 0.5 | 0.750 | 0.511 | 0.539 | 0.275 |

## Tuned BM25 (stage 2 of tune.py)

Dev (122 instances):

| rrf_k \ dense_weight | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 |
| --- | --- | --- | --- | --- | --- | --- |
| 10 | 0.600 | 0.620 | 0.621 | 0.627 | 0.624 | 0.634 |
| 30 | 0.607 | 0.618 | 0.605 | 0.618 | 0.621 | 0.626 |
| 60 | 0.623 | 0.612 | 0.609 | 0.614 | 0.617 | 0.626 |
| 100 | 0.625 | 0.613 | 0.612 | 0.618 | 0.610 | 0.627 |

Test (48 instances):

| rrf_k \ dense_weight | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 |
| --- | --- | --- | --- | --- | --- | --- |
| 10 | 0.434 | 0.465 | 0.512 | 0.513 | 0.501 | 0.492 |
| 30 | 0.507 | 0.514 | 0.534 | 0.524 | 0.510 | 0.503 |
| 60 | 0.519 | 0.524 | 0.545 | 0.536 | 0.511 | 0.505 |
| 100 | 0.523 | 0.524 | 0.545 | 0.536 | 0.506 | 0.505 |

With the tuned BM25, the Spearman correlation of file_mrr between dev and test over the 24 settings is -0.39. Test scores of the setting that dev would choose and of the default:

| setting | rrf_k, dense_weight | test file_recall@5 | test file_mrr | test func_recall@10 | test func_mrr |
| --- | --- | --- | --- | --- | --- |
| best on dev | 10, 0.8 | 0.708 | 0.492 | 0.465 | 0.267 |
| default | 60, 0.5 | 0.771 | 0.545 | 0.571 | 0.301 |
