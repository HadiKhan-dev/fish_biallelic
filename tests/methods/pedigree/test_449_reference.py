"""4.49 compact reference decode, calibration and corrected pedigree evidence."""

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.likelihoods import gather_likelihoods
from haplotype_reconstruction.contracts.painting import TrackStatus
from haplotype_reconstruction.contracts.payload import to_payload
from haplotype_reconstruction.contracts.refit import SiteMiss
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.core.ties import TieSettings
from haplotype_reconstruction.science.evidence.read_model.fit import fixed_model
from haplotype_reconstruction.science.painting.emissions import gather_sites
from haplotype_reconstruction.science.painting.label_continuity import _outcome
from haplotype_reconstruction.science.painting.parameters import INFORMATIVE_SPREAD
from haplotype_reconstruction.science.pedigree.parameters import PreparationParameters
from haplotype_reconstruction.science.pedigree.prepare import prepare_chromosome
from haplotype_reconstruction.science.pedigree.reference import for_pedigree
from haplotype_reconstruction.science.shared.cohort import gather_laws, painting_cohort
from haplotype_reconstruction.science.shared.observation import background_likelihoods, mix_likelihoods, missed_view
from haplotype_reconstruction.stages.painting.contamination import CorrectedLikelihoods
from haplotype_reconstruction.stages.painting.repaint_records import Reader
from tests.methods.pedigree_pd.test_w2b_lean_prepare import _synthetic_painting_and_evidence

pytestmark = pytest.mark.method_unit("pd24", "pd27")


def test_reference_keeps_only_anchored_evidence_classes():
    painting, evidence, cmap = _synthetic_painting_and_evidence()
    comp, = painting.components
    calls = comp.classes.copy()
    status = comp.status.copy()
    calls[3] = [[0, 1, -1], [2, 1, 0]]
    status[3, 0] = [TrackStatus.POOLED_EQUIVALENCE, TrackStatus.LOCAL_ALLELE_EQUIVALENCE,
                    TrackStatus.SWITCH_INTERVAL]
    calls[4] = -1
    status[4] = TrackStatus.INELIGIBLE_NO_EVIDENCE
    eligible = comp.eligible.copy()
    eligible[4] = False
    # The stricter publication threshold abstains throughout. Pedigree uses the
    # evidence threshold and retains whole-trajectory equivalences.
    published = np.full_like(status, TrackStatus.LOW_POSTERIOR_ABSTENTION)
    states = replace(comp.states, classes=((0, 3), (1,), (2,)))
    ref = replace(comp, states=states, classes=calls, status=status, eligible=eligible,
                  published_status=published, published_member_ids=np.zeros_like(calls))
    product = for_pedigree(replace(painting, components=(ref,)), evidence, cmap, PreparationParameters())
    result, = product.components
    assert product.sample_ids == painting.sample_ids
    # The projection stores the original centers unchanged.
    assert_array_equal(result.centers, comp.bins.centers)
    assert_array_equal(result.bin_sizes, [10, 10, 10])
    assert_array_equal(result.named_alleles, states.named_alleles)
    assert result.state_classes.dtype == np.int16
    assert_array_equal(result.state_classes, [
        [[0, 1], [-1, 0], [2, 1]],  # background
        [[1, 0], [1, 1], [2, -1]],  # unanchored
        [[-1, 1], [0, 1], [0, 2]],  # low posterior
        [[0, 2], [-1, 1], [-1, 0]],
        [[-1, -1], [-1, -1], [-1, -1]],
    ])


def test_reference_preserves_empty_component_and_skips_its_evidence():
    painting, evidence, cmap = _synthetic_painting_and_evidence()
    comp, = painting.components
    bins = comp.bins
    empty = replace(comp, bins=replace(
        bins, starts=bins.starts[:0], stops=bins.stops[:0], centers=bins.centers[:0],
        edges=bins.edges[:1], window_index=bins.window_index[:0],
    ), classes=comp.classes[:, :, :0], status=comp.status[:, :, :0])
    reference = for_pedigree(replace(painting, components=(empty,)), evidence, cmap, PreparationParameters())
    assert reference.components[0].state_classes.shape == (len(painting.sample_ids), 0, 2)
    prepared = prepare_chromosome(reference, None, cmap, PreparationParameters())
    assert not prepared.components


@pytest.mark.parametrize("markers_per_bin, seen, active", [(1, True, False), (2, False, False), (2, True, True)])
def test_reference_support_uses_selected_observations_and_full_evidence_span(markers_per_bin, seen, active):
    painting, evidence, cmap = _synthetic_painting_and_evidence(uniform_gl=True)
    config = PreparationParameters(markers_per_bin=markers_per_bin)
    gl = evidence.likelihoods.copy()
    observed = evidence.observed.copy()
    # The only informative cell is a bin endpoint, omitted at a one-marker midpoint selection.
    gl[0, 0] = [.95, .04, .01]
    observed[0, 0] = seen
    evidence = replace(evidence, likelihoods=gl, observed=observed, search_alleles_reversed=True)
    comp, = painting.components
    states = replace(comp.states, positions=comp.states.positions[:-1],
                     named_alleles=comp.states.named_alleles[:, :-1], site_indices=comp.states.site_indices[:-1],
                     background_frequency=comp.states.background_frequency[:-1])
    bins = replace(comp.bins, stops=np.array([10, 20, 29]), edges=np.array([1000, 11000, 21000, 29001]))
    painting = replace(painting, components=(replace(comp, states=states, bins=bins),))
    projection = for_pedigree(painting, evidence, cmap, config)
    prepared = prepare_chromosome(projection, None, cmap, config)
    expected = prepare_chromosome(painting, evidence, cmap, config)
    assert (prepared.omitted_reason is None) == active
    assert prepared.omitted_reason == expected.omitted_reason
    assert prepared.search_alleles_reversed
    # The full map span includes the unpainted final site, even if the component is omitted.
    assert_allclose(prepared.configured_morgans, expected.configured_morgans, rtol=1e-9, atol=1e-10)
    if active:
        assert_array_equal(prepared.components[0].bin_sizes, expected.components[0].bin_sizes)
        assert_array_equal(prepared.components[0].named_alleles, expected.components[0].named_alleles)
    with pytest.raises(InputError, match="marker selection"):
        prepare_chromosome(projection, None, cmap, PreparationParameters(markers_per_bin=3))


def test_corrected_evidence_spread_and_prepared_projection_round_trip():
    painting, evidence, cmap = _synthetic_painting_and_evidence()
    comp, = painting.components
    # The stored cohort posteriors intentionally disagree with the original evidence law.
    laws = np.zeros((len(evidence.sample_ids), len(evidence.positions), 2), np.float32)
    laws[:, :, 0] = .95
    ordinary = replace(painting, components=(replace(comp, genotype_laws=laws),),
                       allele_misread=.001, robustness_epsilon=.05)
    rates = np.zeros(len(evidence.positions))
    rates[::3] = .02
    override = np.broadcast_to(np.array([.9, .05, .05]), (len(evidence.sample_ids), 1, 3)).copy()
    # The production contamination view replaces flagged rows before allele loss
    # and excludes them from sparse conversion/misfit overrides (NaN sentinel).
    override[1] = np.nan
    flagged = np.broadcast_to(np.array([.01, .08, .91]), (1, len(rates), 3)).copy()
    source = CorrectedLikelihoods(evidence.likelihoods, np.array([1]), flagged)
    corrected = replace(evidence, likelihoods=missed_view(
        source, rates, override_sites=np.array([1], np.int64), override_gl=override,
    ))
    projected = for_pedigree(ordinary, corrected, cmap, PreparationParameters(markers_per_bin=4))
    decoded = Reader("test", "refit_reference").decode(to_payload(projected))
    assert not decoded.components[0].state_classes.flags.writeable
    sites = np.arange(len(corrected.positions), dtype=np.int64)
    raw, seen = gather_sites(corrected.likelihoods, corrected.observed, sites, slice(None))
    assert_allclose(raw[1, 1:3], flagged[0, 1:3], rtol=1e-9, atol=1e-10)
    untouched = np.arange(len(evidence.sample_ids)) != 1
    assert_allclose(raw[untouched, 1], override[untouched, 0], rtol=1e-9, atol=1e-10)
    old_law = painting_cohort(ordinary, corrected.positions, corrected.loo_frequencies)

    def spread(law):
        background = background_likelihoods(raw, gather_laws(law, sites))
        mixed = mix_likelihoods(raw, background, ordinary.robustness_epsilon, ordinary.allele_misread)
        return np.ptp(mixed, axis=2)

    old, new = spread(old_law), spread(corrected.loo_frequencies)
    # The additive term cancels. Compare well above floating-point subtraction error.
    assert_allclose(old, new, rtol=1e-9, atol=1e-10)
    assert_array_equal(seen & (old > INFORMATIVE_SPREAD), seen & (new > INFORMATIVE_SPREAD))

    def prepare(product):
        return prepare_chromosome(product, corrected, cmap, PreparationParameters(markers_per_bin=4))

    expected, current = prepare(ordinary), prepare(decoded)
    for name in ("named_alleles", "state_classes", "bin_sizes"):
        assert_array_equal(getattr(current.components[0], name), getattr(expected.components[0], name))


@pytest.mark.parametrize("site_class, donor", [
    (None, False), ("conversion", False), ("misfit", False), (None, True), ("misfit", True),
])
def test_refit_decode_uses_corrected_grid_and_resumes_compact_record(tmp_path, monkeypatch, site_class, donor):
    from haplotype_reconstruction.stages.discovery import records as discovery
    from haplotype_reconstruction.stages.evidence import records as ev
    from haplotype_reconstruction.stages.inputs import products
    from haplotype_reconstruction.stages.painting import calibration_records, contamination, records, repaint
    from haplotype_reconstruction.stages.painting.evidence_windows import WindowEvidence
    from haplotype_reconstruction.stages.refit import records as refit, tasks as refit_tasks
    from haplotype_reconstruction.stages.relatedness import working_map
    from haplotype_reconstruction.store.protocol import resume
    from haplotype_reconstruction.store.store import CheckpointStore

    painting, original, cmap = _synthetic_painting_and_evidence(read_classes=5)
    accepted = _outcome("accepted", accepted=True, row_maps=np.array([[1, 0, 2]]))
    n, length = original.observed.shape
    comp, = painting.components
    # The original evidence LOO and the fine dosage laws disagree at the misfit site.
    laws = np.broadcast_to(np.array([.95, .01], np.float32), (n, length, 2)).copy()
    component = replace(comp, genotype_laws=laws, pair_states=np.zeros((n, 3, 1, 2), np.uint8),
                        pair_masses=np.full((n, 3, 1), .75, np.float32))
    full = replace(painting, components=(component,), label_continuity=(accepted,))
    need_laws = donor or site_class == "misfit"
    fine = full if need_laws else replace(painting, label_continuity=(accepted,))
    store = CheckpointStore(tmp_path)
    store.bind_layout()
    file = store.contig(fine.contig)
    request = Reader("reference-id", "refit_reference")
    panels, read_setup, fine_request = (object(),), object(), SimpleNamespace(identity="fine-id")
    reference_law = original.loo_frequencies.copy()

    class Inputs:
        manifest = {"sample_ids": list(fine.sample_ids)}

        def request(self, owner, product, contig, **kwargs):
            if owner is refit:
                assert product == "refit" and kwargs == {"panels": False}
                return refit.Reader("refit-id", product)
            assert owner is records and product == "painting"
            assert kwargs == {"panels": True, "genotypes": need_laws, "emissions": False}
            return fine_request

        def require_receipt(self, req, contig):
            assert req.identity == "refit-id"

        def require(self, req, contig):
            if req is fine_request:
                return fine
            assert req.painting is fine
            return SimpleNamespace(panels=panels)

    calibration = dict(read_detection={"z": 3.0}, robustness_epsilon=.02, allele_misread=.005,
                       path_correlation=.04, confidence_correlation=.07)
    monkeypatch.setattr(products, "task_inputs", lambda root: (Inputs(), store))
    monkeypatch.setattr(repaint, "expected", lambda *a, **kw: request)
    monkeypatch.setattr(ev, "expected", lambda *a, **kw: SimpleNamespace(identity="ev-id"))
    monkeypatch.setattr(repaint, "bound_payload_identity", lambda *a: original.payload_identity)
    monkeypatch.setattr(repaint, "load_calibration_scalars", lambda *a, **kw: (None, calibration))
    monkeypatch.setattr(working_map, "working_map", lambda *a: cmap)
    monkeypatch.setattr(calibration_records, "read_setup", lambda *a: read_setup)
    monkeypatch.setattr(calibration_records, "reference_law", lambda *a: reference_law)
    monkeypatch.setattr(discovery, "copy_mass", lambda *a: SimpleNamespace(mass=.01))
    def load(file, *, counts, expected_identity):
        assert donor and counts and expected_identity == "ev-id"
        return original

    def windows(file, identity, *, coordinates):
        assert not donor and coordinates and identity == "ev-id"
        return nullcontext(WindowEvidence(
            original.contig, original.sample_ids, original.likelihoods, original.observed,
            original.payload_identity, original.loo_frequencies, original.positions, original.search_alleles_reversed,
        ))

    monkeypatch.setattr(ev, "load", load)
    monkeypatch.setattr(repaint, "read_evidence", windows)
    decision = dict(sample_ids=original.sample_ids, flagged=[0, donor, 0, 0, 0], donor=[-1, 2 if donor else -1, -1, -1, -1],
                    donor_alpha=np.full(n, .1), error=np.full(n, .002), donor_error=np.full(n, .002),
                    heterozygote=np.full(n, .5))
    monkeypatch.setattr(contamination, "decision", lambda *a: (None, decision))
    monkeypatch.setattr(contamination, "expected", lambda *a, **kw: SimpleNamespace(identity="cells"))
    cells = dict(fraction_sum=np.full(length, n / 2), observed_count=np.full(length, n))
    monkeypatch.setattr(contamination, "read_matching_header", lambda *a, **k: cells)
    counts = SimpleNamespace(shape=original.counts.shape, gather=lambda s, j: original.counts[s][:, j])
    monkeypatch.setattr(ev, "open_arrays", lambda *a, **kw: nullcontext({"counts": counts}))
    # A donor lookup must share the original painting read.
    monkeypatch.setattr(records, "load", lambda *a, **kw: pytest.fail("redundant fine painting read"))
    site = None
    if site_class:
        weights = [.0001, .9999, 0., 0.] if site_class == "conversion" else [.0001, 0., 0., .9999]
        site = SiteMiss(np.array([4]), np.array([.2]), class_sites=np.array([2]),
                        class_weights=np.array([weights]), conversion_grid=np.array([.2]), misfit_grid=np.array([.4]))
    monkeypatch.setattr(refit, "site_miss", lambda *a: site)
    model = fixed_model(.002, n)
    monkeypatch.setattr(refit, "deployed_read_model", lambda *a: model)
    # Founder refit and family phase supply the complete fine painting for site overrides.
    base = store, Inputs.manifest, fine.contig
    fitted = refit_tasks._site_miss_with_overrides(*base, original, full, read_model=model)
    corrected, rows = contamination.corrected_evidence_with_rows(
        *base, original, evidence_identity="ev-id", painting=full,
    )
    phase = refit.missed_evidence(*base, corrected, corrected_rows=rows, painting=full, read_model=model)

    def builder(file, evidence_id, cohort, correlation, params, **kwargs):
        assert evidence_id == "ev-id" and cohort is reference_law
        assert kwargs["corrected_rows"] == rows and kwargs["read_setup"] is read_setup
        assert (kwargs["resident"] is not None) == donor
        assert kwargs["label_correlation"] is None
        assert_allclose([correlation, kwargs["fixed_error"]], [.07, .002], rtol=1e-9, atol=1e-10)
        return object()

    decoded = []

    def decode(panel, evidence, parameters, genetic_map, **kwargs):
        assert panel is panels and genetic_map is cmap
        sites = np.arange(length)
        actual = gather_likelihoods(evidence.likelihoods, sites)
        # The two downstream callers use the same site law, including the QC-A exception.
        assert_allclose(actual, gather_likelihoods(phase.likelihoods, sites), rtol=1e-9, atol=1e-10)
        if site_class:
            keep = np.arange(n) != 1 if donor else np.ones(n, bool)
            assert_allclose(actual[keep, 2], fitted.override_gl[keep, 0], rtol=1e-9, atol=1e-10)
            if site_class == "misfit":
                omitted = refit_tasks._site_miss_with_overrides(*base, original, painting, read_model=model)
                assert np.max(np.abs(actual[keep, 2] - omitted.override_gl[keep, 0])) > .01
        if donor:
            assert rows == (1,)
            assert_allclose(actual[1, 2], corrected.likelihoods[1, 2], rtol=1e-9, atol=1e-10)
        assert parameters.reference_grid and parameters.estimation_iterations == 8
        assert kwargs["reference_only"] and not kwargs["label_errors"] and kwargs["follow_task"]
        continuity, = kwargs["label_continuity"]
        assert not continuity.accepted and continuity.row_maps is None and continuity.reason == accepted.reason
        assert_allclose([parameters.read_state.detection_z, kwargs["site_correlation"],
                         kwargs["confidence_correlation"], kwargs["copy_mass"]],
                        [3., .04, .07, .01], rtol=1e-9, atol=1e-10)
        # The reference evidence disagrees with fine. Only the second decode must reach pedigree.
        comp, = fine.components
        classes = comp.classes.copy()
        classes[0, 0, 0] = 2
        out = replace(fine, components=(replace(comp, classes=classes),), parameters=parameters)
        decoded.append(out)
        kwargs["progress"].save("decode", {"done": True})
        return out

    monkeypatch.setattr(repaint, "build_emission_builder", builder)
    monkeypatch.setattr(repaint, "paint_chromosome", decode)
    resolved = SimpleNamespace(parameters=SimpleNamespace(
        evidence=SimpleNamespace(read_model=SimpleNamespace(fixed_error=.002)), painting=fine.parameters,
        pedigree=SimpleNamespace(preparation=PreparationParameters()),
    ))
    args = (str(tmp_path), fine.contig, resolved, None, TieSettings())
    done = repaint.run(*args)
    assert len(done) == 1 and file.has("complete/repaint")
    assert not list(tmp_path.rglob("*.repaint.partial"))
    assert repaint.run(*args) == done and len(decoded) == 1
    record = resume(file, request.key, request.identity)
    assert set(record.payload["components"][0]) == {
        "centers", "named_alleles", "state_classes", "bin_sizes",
    }
    product = request.decode(record.payload)
    assert product.components[0].state_classes[0, 0, 0] == 2
    expected = for_pedigree(decoded[0], phase, cmap, PreparationParameters())
    assert_array_equal(product.components[0].state_classes, expected.components[0].state_classes)
    assert_array_equal(product.components[0].named_alleles, expected.components[0].named_alleles)


@pytest.mark.parametrize("coverage", ["late", "unobserved", "resume"])
def test_reference_support_reuses_corrected_windows_and_rechecks_missing_batches(coverage, tmp_path):
    from haplotype_reconstruction.science.pedigree.prepare import ReferenceSupport
    from haplotype_reconstruction.science.shared.observation import MissedLikelihoods
    from haplotype_reconstruction.stages.painting.evidence_windows import windowed_emissions
    from haplotype_reconstruction.store.container import CheckpointFile
    from haplotype_reconstruction.store.protocol import open_windows, publish

    painting, evidence, cmap = _synthetic_painting_and_evidence(uniform_gl=True)
    painting = replace(painting, allele_misread=0.01)
    comp, = painting.components
    bins = comp.bins
    config = PreparationParameters(markers_per_bin=2)
    sites = comp.states.site_indices
    gl = evidence.likelihoods.copy()
    seen = evidence.observed.copy()
    gl[0, 4] = [0.9, 0.05, 0.05]  # Unselected midpoint cannot make the component informative.
    gl[-1, -1] = [0.9, 0.05, 0.05]
    seen[-1, -1] = coverage != "unobserved"
    file = CheckpointFile(tmp_path / "ev.ckpt", name="chr1", kind="contig")
    publish(file, "dense", "id", {"gl": gl, "observed": seen})
    with open_windows(file, "dense", "id", ("gl", "observed")) as arrays:
        source = MissedLikelihoods(arrays["gl"], np.full(len(sites), 0.02))
        observed = arrays["observed"]
        support = ReferenceSupport(config.markers_per_bin)
        # Multiple sample batches and site windows. Resume has restored the final batch
        # without rereading its observations. Other cases have complete coverage.
        samples = slice(0, 4 if coverage == "resume" else 5)
        windowed_emissions(
            source, observed, sites, samples, comp.states.alt_probability(),
            comp.states.background_frequency, bins.starts, bins.stops, painting.parameters,
            cohort=evidence.loo_frequencies, robustness_epsilon=painting.robustness_epsilon,
            site_correlation=0.0, allele_misread=painting.allele_misread,
            sample_tile=2, window_bytes=500, observe_reference=support.observe,
        )
        calls = []
        gather = source.gather

        def count_gathers(rows, columns):
            calls.append(len(columns))
            return gather(rows, columns)

        source.gather = count_gathers
        window = SimpleNamespace(positions=evidence.positions, likelihoods=source, observed=observed,
                                 loo_frequencies=evidence.loo_frequencies, search_alleles_reversed=False)
        actual, = for_pedigree(painting, window, cmap, config, support=support).components
        assert bool(calls) == (coverage == "resume")
        expected, = for_pedigree(painting, window, cmap, config).components
    assert actual.named_alleles.shape[1] == (0 if coverage == "unobserved" else 6)
    assert_array_equal(actual.named_alleles, expected.named_alleles)
    assert_array_equal(actual.bin_sizes, expected.bin_sizes)


def test_selected_support_uses_each_samples_exact_dictionary_and_dense_mask():
    from haplotype_reconstruction.contracts.observations import pair_views
    from haplotype_reconstruction.science.evidence.compact import build_likelihoods
    from haplotype_reconstruction.science.pedigree.prepare import _read_support

    # Distinct counts force 8-bit, 16-bit and dense samples in a single component.
    n = 512
    counts = np.zeros((3, n, 2), dtype=np.int32)
    counts[0, -1, 0] = 1
    counts[1, 2:302, 1] = np.arange(1, 301)
    counts[2, 1:, 0] = np.arange(1, n)
    coded = build_likelihoods(counts, np.full(3, 0.02), np.full(3, 0.5), 0.04, 64)
    assert_array_equal(coded.widths, [1, 2, 0])
    _, mask = pair_views(coded, counts)
    for excluded, columns, expected in (
        (None, [0], False), (None, [0, 1], True), (None, [0, 511], True),
        ([False, False, True], [0, 1], False), ([False, False, True], [0, 2], True),
        ([False, False, True], [0, 511], True),
    ):
        seen = mask if excluded is None else replace(mask, excluded=np.array(excluded))
        col = np.array(columns, dtype=np.int64)
        view = SimpleNamespace(likelihoods=coded, observed=seen)
        dense = SimpleNamespace(likelihoods=coded.materialise(), observed=seen.materialise())
        assert _read_support(view, col, 0.97, 0.01) == expected
        assert _read_support(dense, col, 0.97, 0.01) == expected
