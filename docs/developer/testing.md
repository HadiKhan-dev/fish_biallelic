# Validation suite

The unified test suite lives in `tests/` and runs through `tests/run_suite.py`
across all available CPU cores on one node:

```sh
python tests/run_suite.py --fast
python tests/run_suite.py
python tests/run_suite.py tests/methods/pedigree_pd
```

The suite is organised into four directories plus traceability checks:

| Path | Scope |
|---|---|
| `tests/methods/` | Stage- and component-level scientific, statistical and numerical unit tests (no pipeline builds) |
| `tests/platform/` | Architecture layer boundaries, CLI contracts, store/resume, scheduler, packaging and runtime lifecycle |
| `tests/pipeline/` | End-to-end equivalence, scatter/resume/core-count invariance, output contracts and truth floors over shared cached simulated runs |
| `tests/docs/` | Parallel documentation checks wrapping `tools/check_docs.py` (pages, generated references, environment reads, docstring links, outputs dictionary and workflow commands) |
| `tests/test_traceability.py` | Method-unit and traceability checks |

`tests/run_suite.py` warms the per-host shared Numba kernel cache in parallel
(`tests/support/kernel_cache.py`), builds any missing shared simulated runs for
the current code digest (`tests/support/runs.py`, skipped with
`python tests/run_suite.py --fast` or when targeting non-`pipeline` paths), and
runs `pytest` with one `pytest-xdist` worker per core (each pinned to one
numerical thread), reporting wall time, CPU time, core utilisation and the
slowest tests.
