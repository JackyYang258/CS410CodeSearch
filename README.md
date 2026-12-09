# Retrieval-Only Evaluation of Code File Localization for Coding Agents

CS410 Fall 2026. Siqi Yang (siqiyang), Xilin Rui (xilinr2), Weidong Wang (weidongw), Ziwen Zeng (ziwenz2)

Before a coding agent can fix a bug, it has to find the code to change. This project measures that step
on its own. `codeloc` takes the text of an issue and a git repository at a given commit, and returns a
ranked list of functions, classes and files to read. It compares four retrieval methods on 48 SWE-bench Lite
issues. Everything runs locally and no LLM is called.

How each part is implemented is explained in [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md). The project plan is in
[docs/PLAN.md](docs/PLAN.md).

## Quick start

Python 3.10 or later and `git` are required.

```bash
pip install -r requirements.txt

python -m codeloc prepare    # clone the 5 repositories (about 285 MB), write data/instances.jsonl
python -m codeloc eval       # build the indexes, run all methods, write results/
python -m codeloc report     # rebuild the tables and figure from saved results
python -m pytest tests
```

The first `eval` embeds about 45,000 distinct chunks. That took 33 minutes on a laptop RTX 5060 and will take
longer on a CPU. Indexes are cached in `cache/` (about 600 MB), and later runs take about a minute.

To search any git repository:

```bash
python -m codeloc search path/to/repo issue.txt --top 10
python -m codeloc search path/to/repo issue.txt --commit v2.1 --method bm25 --no-tests
```

`examples/issue.txt` is a real issue from the benchmark (psf__requests-2674). After `prepare`, this searches
requests at the commit the issue was filed against. The fix is in `requests/adapters.py`:

```bash
python -m codeloc search data/repos/requests.git examples/issue.txt \
    --commit 0be38a0c37c59c4b66ce908731da15b401655113 --method bm25 --no-tests --top 5
```

Only `dense` and `hybrid` (the default) use the embedding model. `identifier` and `bm25` build their index in
seconds without it, so they are the quickest way to try the tool on a CPU. The first `dense` or `hybrid` search of
a commit downloads the model and embeds its code once, and adds the embeddings to the cached index.

The CLI reports a mistake in one line and exits with status 1, for example when the path is not a git repository,
the commit or issue file does not exist, or the issue text is empty.

Each output line is `rank  path:start-end  symbol`. A class or module range covers the whole definition, though
the methods inside it are separate chunks.

## How it works

```
SWE-bench Lite ──> data.py ──> issue, base commit, gold files and functions
                                    │
git repository ──> chunking.py ──> index.py ──> retrieve.py ──> evaluate.py ──> results/
                   AST chunks      BM25 +       4 methods       recall, MRR,
                                   embeddings                   bootstrap
```

| File | Part | What it does |
| --- | --- | --- |
| `codeloc/data.py` | A: data and labels | Selects the instances, clones the repositories, derives gold labels from the patches |
| `codeloc/chunking.py` | B: chunking | Reads files from git at the base commit and splits them with `ast` |
| `codeloc/index.py` | B: indexes | Builds and caches the BM25 and embedding indexes per repository and commit |
| `codeloc/retrieve.py` | C: retrieval | Identifier baseline, BM25, dense, hybrid |
| `codeloc/evaluate.py` | D: evaluation | Metrics, paired bootstrap, tables, figure |
| `codeloc/__main__.py` | D: CLI | `prepare`, `eval`, `report`, `search` |

**Data.** All SWE-bench Lite test instances from requests (6), xarray (5), seaborn (4), pytest (17) and
sphinx (16). The query is the issue text only. The `hints_text` field is not used, because it can contain
discussion written after the issue was opened.

**Gold labels.** Gold files are the Python files that the reference patch edits. SWE-bench Lite only contains
single-file patches, so there is one gold file per instance and File Recall@k is the share of issues whose file
is in the top k. Gold functions are the innermost functions or classes that contain changed lines. A new method
counts as an edit to its class. There are 58 gold functions over 47 instances. The remaining instance
(pytest-5227) only changes a module constant and is left out of the function metrics. Hunks are placed by matching
their context, because the line numbers in one patch (pytest-5103) do not match its base commit.

**Chunking.** Each function or method is one chunk. A class chunk holds the class body without its methods, and
a module chunk holds the remaining top-level code, so every line is indexed once. A file that Python 3 cannot
parse becomes a single module chunk.

**Retrieval.** Every method ranks all chunks of the repository.

| Method | Description |
| --- | --- |
| `identifier` | Approximates grep. Extracts code-like names from the issue (backticks, calls, dotted names, snake_case, camelCase) and counts how many distinct ones each chunk contains, with one extra point if the chunk defines one |
| `bm25` | BM25 with default parameters. Identifiers are indexed whole and split into their parts |
| `dense` | Cosine similarity of `BAAI/bge-small-en` embeddings |
| `hybrid` | Reciprocal rank fusion of `bm25` and `dense` with k=60 |

**Metrics.** A file is ranked by its best chunk. We report Recall@k and MRR for files and for functions. For each
pair of methods we resample the instances 10,000 times and report a 95% interval for the mean difference. No
parameter was tuned on these instances. We tuned BM25 and the fusion on 122 instances from the SWE-bench dev split,
whose repositories do not overlap these. The tuned settings did not beat the defaults on the test set, so all
results below use the defaults. See [tuning/](tuning/README.md).

## Results

Main setting: all Python files in the repository, including tests. Full tables are in
[results/summary.md](results/summary.md) and per-issue scores are in `results/per_instance.jsonl`.

| Method | File R@1 | File R@5 | File R@10 | File MRR | Func R@5 | Func R@10 | Func MRR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| identifier | 0.146 | 0.396 | 0.479 | 0.280 | 0.213 | 0.277 | 0.148 |
| bm25 | 0.250 | 0.583 | 0.812 | 0.412 | 0.316 | 0.390 | 0.183 |
| dense | 0.292 | 0.729 | **0.875** | 0.471 | 0.369 | 0.443 | 0.230 |
| hybrid | **0.333** | **0.750** | 0.812 | **0.511** | **0.465** | **0.539** | **0.275** |

![Recall at k](results/recall_at_k.png)

1. **Hybrid beats BM25 and the identifier baseline.** Its File Recall@5 is 0.167 higher than BM25
   (95% CI 0.062 to 0.271) and 0.354 higher than the identifier baseline (0.188 to 0.521).
2. **Hybrid is not clearly better than dense.** It scores higher on most metrics, but every interval in our
   comparison includes zero (File Recall@5: +0.021, -0.104 to 0.146), and dense is ahead at File Recall@10 and @20.
3. **Name matching depends on the issue naming the code.** In 18 issues the text names the gold file or a gold
   function. There the identifier baseline reaches a File Recall@5 of 0.67. In the other 30 it drops to 0.23, while
   dense only drops from 0.78 to 0.70.
4. **Finding the function is much harder than finding the file.** Hybrid has the right file in the top 10 for 81%
   of issues, but its Function Recall@10 is 0.54.
5. **Test files are strong distractors.** They fill 35% of hybrid's top-5 file slots, since tests often
   resemble the example in the issue. Removing them raises hybrid's File Recall@5 from 0.750 to 0.812 and its MRR
   from 0.511 to 0.608. The `--no-tests` option does this in the CLI.

**Where hybrid fails.** It misses the gold file in the top 5 for 12 issues, 8 of them from pytest. Two patterns
stand out:

- *The symptom is far from the cause.* pytest-7220 reports a wrong path in the output, but the fix is in
  `Node._repr_failure_py`. No method ranks that file above 45.
- *BM25 pulls a good dense result down.* In 4 of the 12, dense alone has the file in the top 5. For pytest-7490,
  dense ranks it 2nd, BM25 21st and hybrid 7th.

## Limitations

- 48 instances from 5 repositories is a small sample. The intervals are wide, and 33 of the instances come from pytest and
  sphinx. We made several comparisons without correcting for that, so borderline intervals should be read carefully.
- The gold labels are the places one reference patch edited. Other useful files to read count as misses.
- The embedding model reads at most 512 tokens. About 40% of the issues and 3-8% of the chunks are longer and get cut.
- `bge-small-en` is a general text model. A code-specific model may do better.
- We measure retrieval only. We did not test whether better rankings lead to more fixed bugs.
