"""Real multi-thread Numba OpenMP team check (runs in a fresh subprocess so xdist's 1-thread workers stay isolated)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_parallel_numba_team_retains_sample_accumulation_order(tmp_path):
    """Run PathWorkspace.state with a real 4-thread Numba OpenMP team and verify agreement with 1 thread.

    Unit tests under pytest-xdist execute with NUMBA_NUM_THREADS=1; this subprocess ensures prange kernels
    are actually exercised with >1 active OpenMP thread even during `--fast`.
    """
    env = {
        "PYTHONPATH": os.pathsep.join((str(ROOT / "tests/methods/selection"), str(ROOT))),
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(tmp_path),
        "TMPDIR": str(tmp_path),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "NUMBA_NUM_THREADS": "4",
        "NUMBA_DISABLE_INTEL_SVML": "1",
        "NUMBA_THREADING_LAYER": "omp",
        "OMP_WAIT_POLICY": "PASSIVE",
    }
    cache_dir = os.environ.get("HR_SUITE_KERNEL_CACHE") or os.environ.get("NUMBA_CACHE_DIR")
    if cache_dir:
        env["NUMBA_CACHE_DIR"] = cache_dir

    script = r"""
import numba
import numpy as np
from haplotype_reconstruction.core.kernels import enable_caches
from haplotype_reconstruction.engine.kernels import (
    install_cache_path_check_once,
    install_compile_lock,
    install_signature_guard,
)
from haplotype_reconstruction.science.selection.parameters import LANE_WIDTH
from haplotype_reconstruction.science.shared.copying_model import EXACT, PathWorkspace
import _builders as B

install_signature_guard()
install_compile_lock()
install_cache_path_check_once()
enable_caches()
assert numba.get_num_threads() == 4, f"expected 4 Numba threads, got {numba.get_num_threads()}"

rng = np.random.default_rng(606)
d = B.simulate_block(rng, n=40, length=7, k=3, depth=3.0)
d["observed"][1, ::2] = False
d["gl"][~d["observed"]] = 1.0 / 3.0
intervals = B.intervals(rng, 7)
frequencies = rng.dirichlet(np.ones(3) * 2.0)
panel = d["founders"].copy()
panel[rng.random(panel.shape) < 0.15] ^= 1

ref = PathWorkspace(3, B.prepared(d["gl"], d["observed"], intervals, threads=1, lane_width=LANE_WIDTH)).state(
    panel, frequencies, EXACT
)
for threads, width in ((4, 8), (4, LANE_WIDTH)):
    got = PathWorkspace(3, B.prepared(d["gl"], d["observed"], intervals, threads=threads, lane_width=width)).state(
        panel, frequencies, EXACT
    )
    for name in ref:
        # 1e-9 rel / 1e-10 abs absorbs any SIMD/FMA/reduction rounding while catching any real thread-race bug.
        np.testing.assert_allclose(got[name], ref[name], rtol=1e-9, atol=1e-10, err_msg=f"{name} t={threads} w={width}")
"""
    res = subprocess.run(
        [sys.executable, "-P", "-c", script],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=180,
    )
    assert res.returncode == 0, res.stdout + res.stderr
