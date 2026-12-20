"""4.45 M-B12: ComponentRefit.inference alignment and fill propagation (A24-02, A40-07; W0-P4 Part C).

``refit_chromosome`` publishes each component's inference as its published calls at the panel's kept sites and -1
elsewhere, after the primary refit, withhold_unidentified, FR10 and the M-B16 artefact withholding:
- refit fills of released-unknown cells reach the inference on kept sites (4.44 dropped every fill because the
  inference copied the panel's -1); not-kept sites stay -1;
- every cell the refit releases unknown (one scoring carrier, FR10 yield loss, M-B16 artefacts) is -1 in the
  inference too, so family phase never reads an allele the refit declined to publish.

Discrete calls compare exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from haplotype_reconstruction.science.evidence.likelihoods import likelihoods_by_sample
from haplotype_reconstruction.science.refit import run as refit_run
from haplotype_reconstruction.science.refit.parameters import RefitParameters
from haplotype_reconstruction.science.refit.run import refit_chromosome, summary

pytestmark = pytest.mark.method_unit("fr10")


@dataclass(frozen=True)
class _Panel:
    released: np.ndarray
    inference: np.ndarray
    positions: np.ndarray
    kept: np.ndarray

    def site_indices(self) -> np.ndarray:
        return np.arange(self.released.shape[1], dtype=np.int64)


def _fixture(seed: int, *, n_samples: int = 48, K: int = 4, n_sites: int = 80, n_bins: int = 4, deletion: bool = False,
             dropout: bool = False):
    """A painted component with known founders, balanced carriers, 12x reads, a released_reading panel (inference
    -1 exactly where released is -1) with unknown cells for the refit to fill and a few not-kept sites."""
    rng = np.random.default_rng(seed)
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * 50
    edges = np.linspace(positions[0], positions[-1] + 1, n_bins + 1).astype(np.int64)
    edges[-1] = positions[-1] + 1
    site_bin = np.clip(np.searchsorted(edges, positions, side="right") - 1, 0, n_bins - 1)
    truth = rng.integers(0, 2, size=(K, n_sites), dtype=np.int8)
    mono = (truth.sum(axis=0) == 0) | (truth.sum(axis=0) == K)
    truth[0, mono] = 1 - truth[0, mono]
    x0 = np.empty((n_samples, n_bins), dtype=np.int64)
    x1 = np.empty((n_samples, n_bins), dtype=np.int64)
    for b in range(n_bins):
        for n in range(n_samples):
            x0[n, b] = n % K
            x1[n, b] = (n // K) % K
    a0 = truth[x0[:, site_bin], np.arange(n_sites)[None, :]]
    a1 = truth[x1[:, site_bin], np.arange(n_sites)[None, :]]
    yield_map = np.ones((K, n_sites))
    if deletion:
        yield_map[1, 20:60] = 0.0
    r0 = yield_map[x0[:, site_bin], np.arange(n_sites)[None, :]]
    r1 = yield_map[x1[:, site_bin], np.arange(n_sites)[None, :]]
    dp = rng.poisson(12.0 * 0.5 * (r0 + r1)).astype(np.int64)
    w_alt = np.where(a0 == a1, a0.astype(np.float64),
                     np.where(a0 == 1, r0 / np.maximum(r0 + r1, 1e-30), r1 / np.maximum(r0 + r1, 1e-30)))
    if dropout:
        # Founder 3's heterozygotes drop its allele at 90% across sites 65..74.
        het3 = ((x0[:, site_bin] == 3) ^ (x1[:, site_bin] == 3)) & (a0 != a1)
        region = np.zeros(n_sites, dtype=bool)
        region[65:75] = True
        drop = het3 & region[None, :] & (rng.random((n_samples, n_sites)) < 0.9)
        w_alt = np.where(drop, 1.0 - truth[3][None, :], w_alt)
    alt = rng.binomial(dp, np.clip(w_alt * 0.99 + 0.005, 0.0, 1.0))
    counts = np.ascontiguousarray(np.stack([dp - alt, alt], axis=-1), dtype=np.int32)
    err = np.full(n_samples, 0.005)
    het = np.full(n_samples, 0.5)
    gl = likelihoods_by_sample(counts, err, het, 0.0, 64).astype(np.float32)
    freq = np.clip((a0 + a1).mean(axis=0) / 2.0, 0.01, 0.99)
    laws = np.ascontiguousarray(np.repeat(np.stack([(1 - freq) ** 2, freq**2], axis=-1)[None], n_samples, axis=0))

    released = truth.copy()
    released[0, 5:15] = -1  # unknown cells for the primary refit to fill
    released[2, 40:44] = -1
    if dropout:
        released[3, 65:75] = 1 - truth[3, 65:75]  # the collapsed (dropout-miscalled) founder
    kept = np.ones(n_sites, dtype=np.bool_)
    kept[[7, 41, 70]] = False
    inference = np.where(released >= 0, released, -1).astype(np.int8)
    panel = _Panel(released=released, inference=inference, positions=positions, kept=kept)

    paths = np.stack([x0, x1], axis=1).astype(np.int64)
    pair_states = np.zeros((n_samples, n_bins, 1, 2), dtype=np.uint8)
    pair_states[:, :, 0, 0] = np.minimum(x0, x1)
    pair_states[:, :, 0, 1] = np.maximum(x0, x1)
    comp = SimpleNamespace(
        panel=panel, labels=paths, paths=paths,
        states=SimpleNamespace(n_states=K + 1, classes=tuple((r,) for r in range(K)), anchored=np.ones(K, bool),
                               positions=positions, site_indices=np.arange(n_sites, dtype=np.int64)),
        bins=SimpleNamespace(n_bins=n_bins, edges=edges, starts=np.arange(n_bins), window_index=np.arange(n_bins)),
        eligible=np.ones(n_samples, dtype=np.bool_), pair_states=pair_states,
        pair_masses=np.ones((n_samples, n_bins, 1), dtype=np.float32), genotype_laws=None,
        transitions=SimpleNamespace(site_correlation=0.0),
    )
    sample_ids = tuple(f"s{i}" for i in range(n_samples))
    painting = SimpleNamespace(
        contig="c1", sample_ids=sample_ids, components=(comp,), robustness_epsilon=0.003, allele_misread=0.0,
        parameters=SimpleNamespace(read_classes=2, emission_log_floor=1e-12),
    )
    ev = SimpleNamespace(
        contig="c1", sample_ids=sample_ids, positions=positions, likelihoods=gl, observed=counts.sum(axis=2) > 0,
        loo_frequencies=laws, founder_excluded=np.zeros(n_samples, dtype=np.bool_), counts=counts, n_sites=n_sites,
        founder_weights=np.ones(n_samples),
        founder_view=lambda: ev,
    )
    read_model = SimpleNamespace(error_and_heterozygote=lambda: (err, het), heterozygote_inverse_concentration=0.0)
    return painting, ev, read_model, truth


@pytest.mark.parametrize("with_reads", [False, True])
def test_fills_propagate_to_inference_on_kept_sites(with_reads):
    """Primary refit fills populate both ComponentRefit.released and .inference at kept sites; not-kept sites are -1
    in the inference; the inference is exactly the published calls at kept sites (with and without the FR10/M-B16
    read channels)."""
    painting, ev, read_model, truth = _fixture(71)
    rf = refit_chromosome(painting, ev, RefitParameters(), read_model=read_model if with_reads else None)
    (comp,) = rf.components
    panel = painting.components[0].panel
    filled = (panel.released < 0) & (comp.released >= 0)
    assert int(filled.sum()) >= 8
    kept = panel.kept
    assert_array_equal(comp.inference, np.where(kept[None, :], comp.released, -1).astype(np.int8))
    assert np.all(comp.inference[filled & kept[None, :]] >= 0)
    assert np.all(comp.inference[:, ~kept] == -1)
    # The fills are the founders' true alleles (the carriers' reads are clean).
    assert_array_equal(comp.released[filled], truth[filled])
    # The refit's own panel view carries the same inference.
    assert_array_equal(comp.panel.inference, comp.inference)


def test_withheld_cells_masked_in_inference(monkeypatch):
    """Cells withheld by withhold_unidentified, FR10 yield loss or M-B16 artefact withholding are -1 in both
    ComponentRefit.released and .inference."""
    painting, ev, read_model, truth = _fixture(73, deletion=True, dropout=True)
    seen = {}
    original = refit_run.withhold_artefact_alleles

    def _spy(*args, **kwargs):
        out = original(*args, **kwargs)
        seen["withheld"] = out[2]
        return out

    monkeypatch.setattr(refit_run, "withhold_artefact_alleles", _spy)
    rf = refit_chromosome(painting, ev, RefitParameters(), read_model=read_model)
    (comp,) = rf.components
    assert np.all(comp.inference[comp.released < 0] == -1)
    kept = painting.components[0].panel.kept
    assert_array_equal(comp.inference, np.where(kept[None, :], comp.released, -1).astype(np.int8))
    # FR10 acted on the deletion of founder 1 and M-B16 on the dropout-collapsed founder 3.
    assert comp.yield_sites is not None and len(comp.yield_sites) >= 10
    assert int((comp.released[1, 20:60] < 0).sum()) >= 10
    assert "withheld" in seen and seen["withheld"][3, 65:75].sum() >= 5
    assert np.all(comp.released[3, 65:75][seen["withheld"][3, 65:75]] == -1)
    assert np.all(comp.inference[3, 65:75][seen["withheld"][3, 65:75]] == -1)


def test_a24_08_yield_filled_cells_counted_in_class_filled(monkeypatch):
    """A24-08: a cell left -1 by primary refit and filled by FR10 refit_yield_loss is counted in
    FounderRefit.class_filled so class_filled.sum() == summary(rf).filled_alleles."""
    painting, ev, read_model, truth = _fixture(79, deletion=True)
    panel = painting.components[0].panel
    # Mark founder 1 at sites 25..30 unknown (-1) in the input panel; force primary refit to leave them -1,
    # then let FR10 fill them and verify class_filled matches summary.filled_alleles.
    panel.released[1, 25:30] = -1
    panel.inference[1, 25:30] = -1
    orig_refit = refit_run.refit_alleles

    def _leave_yield_uncalled(released, *args, **kwargs):
        calls, gain, guard, cell_class, cert = orig_refit(released, *args, **kwargs)
        calls = calls.copy()
        cell_class = cell_class.copy()
        calls[1, 25:30] = -1
        cell_class[1, 25:30] = -1
        return calls, gain, guard, cell_class, cert

    def _fill_in_yield(published, inference, kept, *args, **kwargs):
        out_rel = published.copy()
        out_rel[1, 25:30] = truth[1, 25:30]
        out_inf = np.where(np.asarray(kept, dtype=np.bool_)[None, :], out_rel, np.int8(-1)).astype(np.int8)
        return out_rel, out_inf

    def _no_artefacts(released, kept, *args, **kwargs):
        rel = np.asarray(released, dtype=np.int8)
        return rel, np.where(np.asarray(kept, dtype=np.bool_)[None, :], rel, np.int8(-1)).astype(np.int8), np.zeros(rel.shape, bool)

    monkeypatch.setattr(refit_run, "refit_alleles", _leave_yield_uncalled)
    monkeypatch.setattr(refit_run, "refit_yield_loss", _fill_in_yield)
    monkeypatch.setattr(refit_run, "withhold_artefact_alleles", _no_artefacts)
    rf = refit_chromosome(painting, ev, RefitParameters(), read_model=read_model)
    rf_sum = summary(rf)
    assert rf_sum.filled_alleles >= 5
    assert int(rf.class_filled.sum()) == rf_sum.filled_alleles
    (comp,) = rf.components
    assert_array_equal(comp.inference[1, 25:30], np.where(panel.kept[25:30], truth[1, 25:30], -1).astype(np.int8))
