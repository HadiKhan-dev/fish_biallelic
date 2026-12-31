"""A private-read signal changes founder evidence without removing a relative."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from haploom import runs
from haploom.dosages import cohort
from haploom.emissions import emissions
from haploom.family_stage import families, relatedness
from haploom.observations import write_observations
from haploom.quality_stage import assessment
from haploom.resources import NodeBudget
from haploom.simulation import Observations
from haploom.site_quality import classification_error, expected_carriers, survey

# Allow fitted and replayed likelihoods to differ below a meaningful score change.
TOL = dict(rtol=1e-8, atol=1e-8)
PILOT = .001


def _panel(weaker):
    """Three crosses, each with two sampled parents and six offspring."""
    rng = np.random.default_rng(92814)
    m = 2048
    bp = 1 + 4000*np.arange(m)
    parents = rng.binomial(1, rng.uniform(.2, .8, m), (3, 2, 2, m))
    # Alternate segregating markers with sites fixed in the cross where a
    # divergent donor can contribute private alleles before the r5 recount.
    parents[..., ::2] = 0
    starts = rng.integers(2, size=(3, 6, 2, 1))
    events = rng.poisson(5*np.diff(bp)/1e8, (3, 6, 2, m-1))
    copy = np.concatenate((starts, events), axis=-1).cumsum(axis=-1) % 2
    children = parents[np.arange(3)[:, None, None, None], np.arange(2)[:, None],
                       copy, np.arange(m)].sum(axis=2)
    dosage = np.concatenate((parents.sum(axis=2), children), axis=1).reshape(-1, m)
    fraction = dosage / 2
    donor = rng.integers(2, size=(2, m))
    mixture = np.array([.11, weaker])[:, None]
    fraction[[0, 10]] = (1-mixture)*fraction[[0, 10]] + mixture*donor
    depth = rng.poisson(18., fraction.shape)
    alt = rng.binomial(depth, .004+.992*fraction)
    ad = np.stack((depth-alt, alt), axis=2).astype(np.int32)

    # Two nearby markers with two strong carriers plus one ambiguous cell.
    # Only the first relies on library 0 to clear the two-carrier rule.
    ad[:, :2] = [18, 0]
    ad[[0, 1], [0, 1]] = [9, 9]
    ad[2, :2] = [9, 9]
    ad[3, :2] = [2, 1]
    return Observations("x", tuple(f"s{i}" for i in range(len(ad))), bp, ad)


def _score(fit, gl, background):
    """Direct one-source likelihood of the saved partition, including all rows."""
    p = fit.sources.frequencies[:, 0]
    prior = np.stack(((1-p)**2, 2*p*(1-p), p*p), axis=1)
    likelihood = np.exp(gl)
    redraw = (likelihood*background).sum(axis=2, keepdims=True)
    likelihood = (1-PILOT)*likelihood + PILOT*redraw
    likelihood /= likelihood.max(axis=2, keepdims=True)
    # Enumerate ALT transmission from a parent of each dosage independently.
    a, b = np.indices((3, 3))/2
    transmission = np.stack(((1-a)*(1-b), a+b-2*a*b, a*b), axis=-1)
    child = np.einsum("nmg,ijg->nmij", likelihood, transmission)

    def parent(i):
        if i < 0:
            return prior
        mass = prior*likelihood[i]
        return mass/mass.sum(axis=1, keepdims=True)

    total = 0.
    for rows, (u, v) in zip(fit.members, fit.parents, strict=True):
        family = child[rows].prod(axis=0)
        mass = parent(u)[:, :, None]*parent(v)[:, None, :]
        total += np.log((mass*family).sum(axis=(1, 2))).sum()
    return total


def test_fitted_weights_preserve_all_family_observations(tmp_path):
    # At 2.35% donor replacement library 10 is about 1.87 score units
    # beyond its flag threshold and well inside the continuous taper.
    block = _panel(.0235)
    write_observations(tmp_path/"input.bcf", block.samples, {"x": int(block.positions_bp[-1])}, [block])
    config = tmp_path/"input.toml"
    config.write_text('[input]\nkind="vcf"\nvcf="input.bcf"\n'
                      '[quality]\nsite_filter="on"\nsample_filter="on"\nread_calibration=true\n')
    node = NodeBudget.application(3, "2GiB")
    root = tmp_path/"run"
    runs.run(config, output=root, stop_after="evidence", budget=node)
    first = relatedness(root, budget=node, outlier=PILOT)
    assert first["sites"] > 0 and not first["reused"]
    assert relatedness(root, budget=node, outlier=PILOT)["reused"]
    with families(root, budget=node, outlier=PILOT) as fit:
        assert fit.samples == block.samples
        assert_array_equal(np.sort(np.concatenate(fit.members)), np.arange(len(block.samples)))
        assert any(len(rows) > 1 for rows in fit.members)
        panel, = fit.sites
    with assessment(root, "x", budget=node) as (qc, reader):
        assert qc.sites.applied and qc.libraries is not None and qc.libraries.applied
        assert qc.fit.diagnostics["status"] == "fitted"
        assert qc.libraries.flagged[0] and not qc.libraries.flagged[1]
        assert qc.clean[0] == 0.  # clipped endpoint by construction
        assert qc.clean[1] > .99
        assert qc.libraries.flagged[10] and .1 < qc.clean[10] < .9
        tile = qc.gather(reader, panel.indices)

    # Both pass the technical screens and would pass r5 at unit weights.
    cells = block.ad[:, :2]
    rate = classification_error(survey(block.ad)[1])
    assert qc.sites.passing[:2].all()
    assert np.all(expected_carriers(cells, np.ones(len(qc.clean)), rate) > 2.1)
    assert_allclose(qc.sites.carriers[:2], expected_carriers(cells, qc.clean, rate), **TOL)
    assert_array_equal(qc.sites.kept[:2], [False, True])

    original = qc.kept[panel.indices]
    assert_array_equal(tile.original, original)
    assert_array_equal(tile.ad, block.ad[:, original])
    # The physical labels come from the public SNPs, independently
    # of read bias. Recover them and the omitted calibration windows.
    import pysam
    with pysam.VariantFile(tmp_path/"input.bcf") as source:
        alleles = np.array([record.alleles for record in source], dtype="S1")
    assert len(np.unique(alleles, axis=0)) == 12
    coding = qc.fit.coding(*alleles[original].T, block.positions_bp[original])
    assert_array_equal(tile.coding, coding)
    raw, seen = emissions(tile.ad, qc.fit, independent=True, coding=coding)
    assert_array_equal(tile.observed, seen)
    assert_array_equal(qc.observed_samples[panel.indices], seen.sum(axis=0))
    assert seen[0].any() and np.ptp(raw[0], axis=1).max() > 1
    assert_allclose(tile.log_likelihoods, raw, **TOL)

    # Founder likelihood mass tapers to uniform. Its dosage fit supplies
    # the marker frequencies and the recipient-excluded pilot background.
    mass = np.exp(raw)
    mass /= mass.sum(axis=2, keepdims=True)
    w = qc.clean[:, None, None]
    founder = np.log(w*mass + (1-w)/3)
    founder -= founder.max(axis=2, keepdims=True)
    assert_allclose(tile.founder, founder, **TOL)
    q, omitted = cohort(founder, seen, leave_one_out=True)
    assert_allclose(tile.background, omitted, **TOL)
    assert_allclose(qc.frequencies[panel.indices], q, **TOL)
    assert_allclose(panel.frequency, q[:, 2]+.5*q[:, 1], **TOL)

    # Beyond the ramp, the mean and both posterior draws use raw
    # likelihoods. Library weights select the person once per pair.
    assert qc.discovery[panel.indices].all() and qc.depth[panel.indices].min() >= 9
    assert seen.any(axis=1).all()
    posterior = mass*q
    posterior /= posterior.sum(axis=2, keepdims=True)
    weights = w*seen[..., None]
    mean = (weights*posterior).sum(axis=0) / weights.sum(axis=0)
    from scipy.special import rel_entr

    posterior = np.where(seen[..., None], posterior, mean)
    joint = np.einsum("ijk,ijl->jkl", w*posterior, posterior)/qc.clean.sum()
    kl = rel_entr(joint, mean[:, :, None]*mean[:, None, :]).sum((1,2))
    assert_allclose(qc.information[panel.indices], kl, **TOL)

    # Substituting the founder view in the family likelihood must fail,
    # even with identical selected sites, slot assignments and priors.
    assert_allclose(fit.score, _score(fit, raw, omitted), **TOL)
    for row in (0, 10):
        changed = raw.copy()
        changed[row] = founder[row]
        assert abs(fit.score - _score(fit, changed, omitted)) > 1.
    assert node.snapshot().cpus == 0
