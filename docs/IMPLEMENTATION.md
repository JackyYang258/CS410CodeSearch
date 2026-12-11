# Implementation

This document explains how `codeloc` works, module by module. For installation and usage, see the
[README](../README.md). For the parameter tuning experiments, see [tuning/README.md](../tuning/README.md).

## Contents

1. [Overview](#1-overview)
2. [Data and gold labels](#2-data-and-gold-labels-codelocdatapy)
3. [Chunking](#3-chunking-codelocchunkingpy)
4. [Indexing and the cache](#4-indexing-and-the-cache-codelocindexpy)
5. [Retrieval methods](#5-retrieval-methods-codelocretrievepy)
6. [Evaluation](#6-evaluation-codelocevaluatepy)
7. [Command-line interface](#7-command-line-interface-codeloc__main__py)
8. [Tests](#8-tests)
9. [Changes from the proposal](#9-changes-from-the-proposal)
10. [Reproducibility notes](#10-reproducibility-notes)

## 1. Overview

The task is code localization: given the text of a bug report and a git repository at a commit, rank the code
a developer or coding agent should read first. We treat it as an information retrieval problem. The documents
are code chunks (functions, classes and module-level code), the query is the issue text, and the relevance
labels come from the files and functions that the reference patch edits.

```
SWE-bench Lite ──> data.py ──> issue, base commit, gold files and functions
                                    │
git repository ──> chunking.py ──> index.py ──> retrieve.py ──> evaluate.py ──> results/
                   AST chunks      BM25 +       4 methods       recall, MRR,
                                   embeddings                   bootstrap
```

| Module | Main functions | Output |
| --- | --- | --- |
| `data.py` | `prepare`, `parse_patch`, `gold_functions`, `load_instances` | `data/instances.jsonl`, bare clones in `data/repos/` |
| `chunking.py` | `chunk_file`, `chunk_repo` | a list of `Chunk` objects |
| `index.py` | `tokenize`, `load_index`, `embed_chunks` | an `Index`, cached in `cache/` |
| `retrieve.py` | `identifier_scores`, `bm25_scores`, `dense_scores`, `hybrid_scores`, `search` | chunks, best first |
| `evaluate.py` | `run`, `score`, `metrics`, `bootstrap_ci`, `report` | `results/per_instance.jsonl`, `summary.md`, `recall_at_k.png` |
| `__main__.py` | `main`, `run_search` | the `prepare`, `eval`, `report` and `search` commands |

Nothing calls an LLM or a remote API. The only network access is cloning the repositories, downloading the
SWE-bench Lite dataset in `prepare`, and downloading the embedding model the first time `dense` or `hybrid` runs.

## 2. Data and gold labels (`codeloc/data.py`)

### Instance selection

`prepare()` loads the `test` split of `princeton-nlp/SWE-bench_Lite` with the `datasets` library and keeps every
instance from five repositories:

| Repository | Instances |
| --- | --- |
| pytest-dev/pytest | 17 |
| sphinx-doc/sphinx | 16 |
| psf/requests | 6 |
| pydata/xarray | 5 |
| mwaskom/seaborn | 4 |

Each repository is cloned once with `git clone --bare` into `data/repos/<name>.git`. A bare clone holds the full
history but no working tree, which saves space: the code at any commit is read directly from git (see section 3),
so nothing is ever checked out.

Each line of `data/instances.jsonl` holds `instance_id`, `repo`, `base_commit`, `issue` (the `problem_statement`
field), `gold_files` and `gold_functions`. The query is the issue text only. The `hints_text` field is left out,
because it can contain discussion written after the issue was opened, which would leak the answer.

### Gold files

`parse_patch(patch)` splits the reference patch into files with the regular expression `^diff --git`, keeps the
Python files, and splits each file into hunks at the `@@ -start,len +start,len @@` headers. It returns
`{path: [(old_start, hunk_lines), ...]}`. The gold files are the keys. Every SWE-bench Lite patch edits a single
file, so each instance has exactly one gold file.

### Gold functions

`gold_functions(path, source, hunks)` maps the changed lines to the innermost function or class that contains
them. It works in four steps:

1. **Place each hunk.** `locate()` finds where the hunk's context and removed lines (`' '` and `'-'` lines)
   occur in the old file and picks the match nearest to the line number in the hunk header. Matching the
   context instead of trusting the header is needed because the line numbers in one patch (pytest-5103) do not
   match its base commit.
2. **Apply the patch.** `apply_hunks()` builds the new file and records the old line number of every removed line
   and the new line number of every added line. Blank lines are ignored.
3. **Map lines to definitions.** Both versions are chunked with `chunk_file()` (section 3), which returns an
   `owner` array: `owner[i]` is the chunk that line `i + 1` belongs to. Removed lines are looked up in the old file
   and added lines in the new file.
4. **Handle new definitions.** If an added line belongs to a function that does not exist at the base commit,
   the label moves up to the enclosing definition (`Class.new_method` becomes `Class`). A new method therefore
   counts as an edit to its class.

Module-level changes (symbol `""`) are not function labels. This gives 58 gold functions over 47 instances.
pytest-5227 only changes a module-level constant, so it has no gold function and is left out of the function
metrics.

## 3. Chunking (`codeloc/chunking.py`)

### Reading files without a checkout

`read_python_files(repo, commit)` runs `git archive <commit>` and reads the resulting tar stream in memory,
keeping every file whose name ends in `.py`. Files are decoded as `utf-8-sig` with `errors="replace"`, so a byte
order mark or an invalid byte never stops indexing. Because nothing is checked out, many commits of the same
repository can be indexed without touching a working tree.

### Splitting a file

Each chunk is a `Chunk` dataclass:

| Field | Meaning |
| --- | --- |
| `path` | file path inside the repository |
| `symbol` | qualified name such as `Session.request`, or `""` for module-level code |
| `kind` | `function`, `class` or `module` |
| `start`, `end` | first and last line, 1-indexed and inclusive |
| `docstring` | the docstring, if any |
| `text` | the source lines that belong to this chunk |

`chunk_file(path, source)` parses the file with `ast.parse` and walks the tree with `_definitions()`, which
yields every `FunctionDef`, `AsyncFunctionDef` and `ClassDef`. It descends into classes (building dotted names)
and into `if`, `try`, `with` and `except` blocks, so definitions such as `if sys.version_info >= ...: def f()`
are found. A decorator belongs to the definition it decorates, so a chunk starts at its first decorator.

Every line belongs to exactly one chunk, its innermost definition:

- a function or method chunk holds the whole function, including nested functions,
- a class chunk holds the class body without its methods (class attributes, the docstring),
- the module chunk holds the remaining top-level code (imports, constants, top-level statements).

This is done with the `owner` array: it starts with every line owned by the module chunk, and each definition, in
the order `ast` visits them (outer before inner), claims its line range. Inner definitions overwrite their outer
ones. Indexing every line exactly once means no code is counted twice in BM25 statistics, and a method's text
does not also inflate its class.

The `start` and `end` of a class or module chunk still cover the whole definition. That is what the CLI prints, so
a user can open the whole class.

A file that Python 3 cannot parse (Python 2 code, deliberately broken test fixtures) becomes a single module
chunk. `chunk_repo()` chunks every Python file at the commit and drops chunks whose text is empty.

## 4. Indexing and the cache (`codeloc/index.py`)

### What is indexed

Each chunk is turned into one text by `chunk_text()`:

```
<path> <symbol>
<chunk text>
```

Putting the path and qualified name first lets a query match `sessions.py` or `Session.request` even if the
body never mentions them.

### BM25

`tokenize(text)` finds every identifier-like word (`[A-Za-z_]\w+`), lowercases it, and also adds its parts when it
is a compound: `resolve_redirects` adds `resolve` and `redirects`, `HTTPAdapter` adds `http` and `adapter`. Keeping
the whole identifier lets exact names score highly, and the parts let natural language such as "resolve the
redirect" match code. Single characters and numbers on their own are not tokens.

The index is `rank_bm25.BM25Okapi` with its default parameters (`k1 = 1.5`, `b = 0.75`, `epsilon = 0.25`). The
tuning study in `tuning/` found that tuned values did not beat these on the test set.

### Embeddings

The dense model is `BAAI/bge-small-en` through `sentence-transformers` (384 dimensions, at most 512 tokens per
input). Chunk vectors are normalized, so a dot product is the cosine similarity. As the model card recommends,
the query is prefixed with `Represent this sentence for searching relevant passages: ` and the chunks are not.
The model is loaded once per process (`functools.lru_cache`) and only when a dense method needs it.

### Cache layout

```
cache/
  <repository name>/
    <full commit hash>/
      chunks.jsonl      one Chunk per line
      bm25.pkl          the pickled BM25Okapi object
      embeddings.npy    one row per chunk, same order as chunks.jsonl
```

`load_index(repo, commit, dense=True)` works as follows:

1. `resolve_commit()` checks that the path exists, that it is a git repository, and that the commit exists, and
   turns a branch, tag or short hash into the full hash. A problem raises `CodelocError` (section 7).
2. If `bm25.pkl` is missing, it chunks the commit, writes `chunks.jsonl`, then writes `bm25.pkl`. The BM25 file is
   written last, so its presence means the chunks are complete.
3. Only if `dense=True` and `embeddings.npy` is missing, it embeds the chunks and saves them.
4. It returns an `Index(chunks, bm25, embeddings)`. `embeddings` is `None` when `dense=False`.

Building the embeddings only when they are needed means the `identifier` and `bm25` methods work without
`sentence-transformers` or PyTorch, and an index first built for BM25 gains its embeddings the first time `dense`
or `hybrid` runs on it.

**Reusing vectors across commits.** `embed_chunks()` loads the embeddings of every cached commit of the same
repository and only embeds chunk texts it has not seen. Most functions do not change between nearby commits, so
the 48 instances need only about 45,000 distinct chunks to be embedded.

## 5. Retrieval methods (`codeloc/retrieve.py`)

Every method gives a score to every chunk of the index. `search()` sorts by score with a stable sort, so ties keep
the order of `chunks.jsonl` (sorted by path, then by position in the file).

### `identifier`: the grep baseline

This approximates what a developer or agent does first: grep for names mentioned in the issue.
`identifiers(issue)` removes URLs and then collects:

- names followed by `(`, as in `merge_setting(`,
- every word inside backticks,
- every part of a dotted name, as in `requests.sessions.Session`,
- every snake_case or camelCase word.

It drops names shorter than three characters, names starting with a digit, and Python keywords.

A chunk's score is

```
score = (number of distinct names it contains)
      + 1 if the chunk defines one of the names
      + total / (total + 1)
```

where `total` is the number of matches counting repeats. The last term is always below 1, so it only breaks ties
in favour of chunks that mention the names more often. Names are matched as whole words with one compiled regular
expression. An issue with no code-like names gives every chunk a score of 0.

### `bm25`

The issue is tokenized with the same `tokenize()` as the chunks, and `BM25Okapi.get_scores()` scores every chunk.
Code blocks in the issue (tracebacks, examples) are kept. The tuning study found that stripping them hurts,
because they often name the functions involved.

### `dense`

The score is the dot product between the chunk vectors and the embedded, prefixed query. Issues and chunks
longer than 512 tokens are truncated by the model.

### `hybrid`: reciprocal rank fusion

Hybrid combines the BM25 and dense rankings with reciprocal rank fusion (Cormack et al., SIGIR 2009):

```
score(chunk) = 1 / (k + rank_bm25(chunk)) + 1 / (k + rank_dense(chunk)),   k = 60
```

Ranks start at 1. RRF uses only ranks, so it needs no normalization of BM25 scores (unbounded) against cosine
similarities (between -1 and 1). The constant `k = 60` is the value from the original paper. Weighted fusion and
other values of `k` were tried in `tuning/` and did not carry over from the dev set to the test set.

## 6. Evaluation (`codeloc/evaluate.py`)

### From chunks to files and functions

`score(chunks, instance)` turns one ranked list of chunks into two rankings:

- **Files:** each file appears at the position of its best chunk (`dict.fromkeys` keeps the first occurrence).
- **Functions:** each `(path, symbol)` pair appears at the position of its best chunk. Module chunks have no symbol
  and are skipped.

### Metrics

`metrics(ranked, gold, prefix)` computes, for one instance:

- **Recall@k** for k in 1, 3, 5, 10, 20: the share of gold items in the top k. With one gold file, File Recall@k is
  1 or 0. An instance with two gold functions and one in the top k scores 0.5.
- **MRR:** `1 / rank` of the best-ranked gold item, or 0 if none appears.

The reported numbers are means over instances: 48 for files, 47 for functions.

### Two corpora

`run()` scores every method on every instance twice: once on all Python files, and once with test files removed
from the ranking. `is_test(path)` treats a file as a test file if one of its folders is `test`, `tests` or
`testing`, or if its name is `test_*.py`, `*_test.py`, `test.py`, `tests.py` or `conftest.py`. The second setting
measures how much test files, which often resemble the example code in an issue, push the real file down.

### Paired bootstrap

To compare two methods, `report()` takes the per-instance difference of a metric and `bootstrap_ci()` resamples
the instances with replacement 10,000 times (fixed seed 0). The 2.5th and 97.5th percentiles of the resampled means
give a 95% interval. A star marks an interval that excludes 0. The comparison is paired because both methods are
scored on the same resampled instances, which removes the variation in difficulty between issues.

### Groups

`names_gold(instance)` checks whether the identifiers extracted from the issue include the stem of the gold file
name or the last part of a gold function name. The report gives File Recall@5 per repository and for issues that
do and do not name their gold code. This separates "the issue tells you where to look" from real retrieval.

### Outputs

- `results/per_instance.jsonl`: one row per instance, method and corpus, with every metric.
- `results/summary.md`: the tables, written by `report()` from the per-instance file.
- `results/recall_at_k.png`: Recall@k curves for files and functions.

`python -m codeloc report` rebuilds the tables and figure from `per_instance.jsonl` without rerunning retrieval.

## 7. Command-line interface (`codeloc/__main__.py`)

The CLI uses `argparse` with one subcommand per task:

| Command | What it calls |
| --- | --- |
| `prepare` | `data.prepare()` |
| `eval` | `evaluate.run()`, then `evaluate.report()` |
| `report` | `evaluate.report()` |
| `search REPO ISSUE` | `run_search()` |

`run_search()` does the following:

1. Checks that `--top` is at least 1.
2. `read_issue()` reads the issue from a file, or from standard input when the argument is `-`, and rejects an
   empty issue.
3. Loads the index with `dense=True` only for `dense` and `hybrid` (the `DENSE_METHODS` set in `retrieve.py`).
4. Ranks the chunks, removes test files if `--no-tests` is given, and prints the top results as
   `rank  path:start-end  symbol`.

**Errors.** Mistakes in user input raise `CodelocError`, defined in `index.py`: a missing path, a folder that is not
a git repository, an unknown commit, a missing or empty issue file, `--top` below 1, a commit with no Python code,
and `dense` or `hybrid` without `sentence-transformers` installed. `main()` catches only this exception and exits
with status 1 and a one-line message such as `codeloc: error: commit 'v999' not found in ...`. Other exceptions are
bugs, and are left to show a full traceback.

## 8. Tests

`python -m pytest tests tuning/tests` runs 20 tests in about a second. None of them needs the embedding model or
network access.

- `tests/test_codeloc.py`: chunking (line ownership, a decorated property, nested functions, unparsable files),
  gold function mapping (an edit inside a function, a new method, a module-level edit, a hunk header with wrong
  line numbers), tokenization, the identifier extractor, test file detection, the metrics and the bootstrap.
- `tests/test_cli.py`: builds a small git repository in a temporary folder and checks that `bm25` and
  `identifier` never call the embedding model, that embeddings can be added to an index built without them (with
  a stand-in encoder), and that each kind of user error gives a one-line message and no traceback.
- `tuning/tests/test_tuning.py`: the tuning code gives exactly the same scores as `codeloc` at the default
  settings.

## 9. Changes from the proposal

The plan in [PLAN.md](PLAN.md) was written in October. This is what changed and why.

| Planned | What we did | Why |
| --- | --- | --- |
| 3–5 repositories, 40–60 instances | 5 repositories, 48 instances | The small repositories have only 4–6 instances each, so pytest and sphinx were added to reach the target. |
| Tune BM25 `k1`, `b`, the embedding model and the RRF constant on a separate set | Tuned BM25, code-block stripping, the RRF constant and a fusion weight on 122 SWE-bench dev instances ([tuning/](../tuning/README.md)). The main results keep the defaults. | The tuned settings did not beat the defaults on the test set. Comparing embedding models was taken out of the tuning plan. |
| Test keeping vs. stripping code blocks in the query | Done in `tuning/` | Keeping them is better on both the dev and test sets. |
| Split long functions for the embedding model | Not done | It needs a new chunking scheme and a full re-run. About 3–8% of chunks are truncated at 512 tokens; this is listed as a limitation in the README. |
| Identifier baseline weights file path matches higher | Not done; the baseline counts distinct names and adds a point for definitions | The implemented baseline matches names only. Section 5 describes it, and PLAN.md was updated to match. |
| Metadata in JSONL or SQLite | JSONL, plus a pickled BM25 index and a NumPy array | Simple to inspect and fast enough at this size. |
| Bootstrap with 1,000 resamples | 10,000 resamples | More stable intervals, at a cost of a few seconds. |
| CLI commands `index`, `query`, `eval` | `prepare`, `eval`, `report`, `search` | `search` builds the index on first use, so a separate `index` command was not needed. |
| Failure analysis grouped by cause | Groups by repository and by whether the issue names the gold code, the effect of test files, and a case study of hybrid's 12 misses (README) | These were the patterns that explained most of the misses. |

## 10. Reproducibility notes

- **Determinism.** BM25, the identifier baseline and RRF are deterministic, and sorting is stable. The bootstrap
  uses a fixed seed. The embeddings can differ in the last digits between hardware and library versions, which can
  move a chunk by one place where two scores are almost equal. The tuning study saw this once (pytest-5413, one
  function moving from rank 973 to 974).
- **Pinned versions.** `requirements.txt` pins every direct dependency.
- **Cache.** Delete `cache/` to rebuild every index from scratch. The cache key is the repository folder name and
  the full commit hash, so two different repositories with the same folder name should not share a cache.
- **Hardware.** The first `eval` embeds about 45,000 chunks: 33 minutes on a laptop RTX 5060, longer on a CPU.
  `identifier` and `bm25` need no GPU and no PyTorch.
- **Intel Macs.** PyTorch stopped publishing Intel macOS builds after 2.2.2. On an Intel Mac, `dense` and `hybrid`
  work with `torch==2.2.2`, `numpy<2` and `transformers>=5.0,<5.1` alongside `sentence-transformers==6.1.0`. The
  first run downloads the model (about 133 MB) and may print nothing for a few minutes.
