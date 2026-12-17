"""Global block bound, carrier masks and coherent diagnostic rates."""
from types import SimpleNamespace

import numpy as np
from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters
from haplotype_reconstruction.science.observation import run
from haplotype_reconstruction.science.observation.estimate import two_level_rate
from haplotype_reconstruction.science.observation.parameters import ObservationParameters
from haplotype_reconstruction.stages.observation.tasks import _limit_counts


def test_pilot_ceiling_applies_after_minima_and_rounding():
    for m, n, wanted in ((3, 20000, 171), (150, 4, 4)):
        blocks = {str(i): n for i in range(m)}
        counts = _limit_counts(dict.fromkeys(blocks, wanted), blocks, 4, 512)
        assert sum(counts.values()) == 512
        assert max(counts.values()) - min(counts.values()) == 1
        assert _limit_counts(dict.fromkeys(reversed(blocks), wanted), blocks, 4, 512) == counts


def test_two_level_returns_scored_pair_without_applying_floor():
    grid = np.array([1e-7, 1e-5, 0.3])
    result = two_level_rate(np.zeros((2, len(grid))), 10, grid, 0.01)
    # Both entries are a direct copy of the same grid value.
    assert result.outlier_rate == result.unexplained_rate == grid[0]
    assert result.floor > result.outlier_rate


def test_pilot_invariant_to_unsupported_latent_bits(monkeypatch):
    n, m = 8, 42
    gl = np.broadcast_to([0.98, 0.01, 0.01], (n, m, 3)).copy()
    seen = np.ones((n, m), bool)
    seen[0, 5:] = False
    evidence = SimpleNamespace(block=0, informative=True, cohort=np.full((n, m, 2), 0.25),
                               kept=np.ones(m, bool), observed=seen, likelihoods=gl)
    panel = np.zeros((1, m), np.int8)
    mask = np.zeros_like(panel, bool)
    mask[0, 3] = True
    fit = SimpleNamespace(latent=panel, latent_unknown=mask)
    monkeypatch.setattr(run, "discover_block", lambda *a, **kw: fit)
    obs = ObservationParameters()
    a = run.pilot_fit(evidence, DiscoveryParameters(), obs, bin_reset=1e-4)
    panel[mask] = 1
    b = run.pilot_fit(evidence, DiscoveryParameters(), obs, bin_reset=1e-4)
    assert a.unit_cells < a.cells and a.unit_cells > 0
    assert a.cells == b.cells
    # A changed unused bit must leave all grid likelihoods unchanged to numerical precision.
    np.testing.assert_allclose(a.grid, b.grid, rtol=1e-9, atol=1e-9)
    assert panel[0, 3] == 1
