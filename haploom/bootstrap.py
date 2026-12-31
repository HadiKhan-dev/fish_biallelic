"""Numerical policy for an application or fresh worker, before numerical imports."""

import os
import sys


def configure() -> dict[str, str]:
    """Use one numerical thread per CPU slot. Return the inherited settings.

    Call at the application boundary before importing numerical libraries
    or launching a forkserver. A process that already loaded incompatible
    libraries needs a fresh interpreter. Environment changes alone cannot
    reliably resize existing pools or change compiled math intrinsics.
    """
    import multiprocessing as mp

    from threadpoolctl import threadpool_info

    for library in threadpool_info():
        if library["user_api"] in ("blas", "openmp") and library["num_threads"] != 1:
            raise ValueError(f"{library['internal_api']} already uses {library['num_threads']} threads, expected 1")
    numexpr = sys.modules.get("numexpr")
    if numexpr is not None and numexpr.get_num_threads() != 1:
        raise ValueError("NumExpr already loaded with multiple threads")
    numba = sys.modules.get("numba")
    if numba is not None:
        if not numba.config.DISABLE_INTEL_SVML:
            raise ValueError("Numba already loaded without disabling SVML")
        if numba.config.THREADING_LAYER != "omp":
            raise ValueError("Numba already loaded with a different threading layer, expected omp")
        if numba.config.NUMBA_NUM_THREADS != 1:
            raise ValueError("Numba already loaded with multiple threads")

    settings = dict(
        OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
        OMP_NUM_THREADS="1", OMP_WAIT_POLICY="PASSIVE", BLOSC_NTHREADS="1",
        NUMEXPR_NUM_THREADS="1", NUMEXPR_MAX_THREADS="1",
        NUMBA_NUM_THREADS="1", NUMBA_THREADING_LAYER="omp", NUMBA_DISABLE_INTEL_SVML="1",
    )
    os.environ.update(settings)
    # Both the CLI and in-process API use this worker policy. The
    # forkserver itself starts only when processes are needed.
    mp.set_forkserver_preload(["haploom.experiment", "numba", "scipy.special", "scipy.optimize",
                               "haploom.local_stage", "haploom.family_stage", "haploom.quality_stage",
                               "haploom.staging", "haploom._forkserver"])
    return settings
