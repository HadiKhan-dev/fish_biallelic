"""Known emitting genotypes, private samples and their reported AD."""

import numpy as np

from haploom.experiment import Experiment
from haploom.genetic_map import load_map
from haploom.simulator import VerifiedSimulation, simulate_to_directory
from haploom.variants import read_variants


def _design(path, founders, *, children=(), sites=128):
    """Founder homologues are constant. One row per individual in private order."""
    bp = 1 + np.arange(sites, dtype=np.int64) * 10
    copies = np.asarray([pair for _, pair, _ in founders], np.int8).ravel()
    np.savez(path / "a.npz", positions=bp, alleles=np.repeat(copies[:, None], sites, axis=1))
    rows = ["sample\tparent1\tparent2\tobserved\tsex\tgeneration"]
    rows.extend(f"{name}\t\t\t{seen}\t\t" for name, _, seen in founders)
    rows.extend(f"{name}\t{a}\t{b}\t1\t\t" for name, a, b in children)
    pedigree = path / "family.tsv"
    pedigree.write_text("\n".join(rows) + "\n")
    return dict(source=dict(kind="file", file=path), pedigree=pedigree, seed=291, depth=100,
                generating_rate_cm_per_mb=0, mutation_rate=0, reads=dict(error_rate=0))


def _draw(options):
    return Experiment(options, replicate=0, contigs=("a",)).draw("a")


def _deletion(copies):
    return dict(enabled=True, variants=[dict(contig="a", kind="deletion", start=321, end=961, carriers=copies)])


def test_hidden_donor_has_one_copy_where_recipient_has_none(tmp_path):
    options = _design(tmp_path, [("recipient", (0, 0), 1), ("donor", (0, 1), 0), ("peer", (1, 1), 1)])
    # Both recipient copies and the hidden donor's REF are deleted. The
    # donor is between the two visible rows in the private pedigree.
    options["structure"] = _deletion([0, 1, 2])
    options["reads"].update(contamination_samples=["recipient"], contamination_donors=["donor"],
                            contamination_shares=[1.0])
    obs, truth = _draw(options)
    inside = (obs.positions_bp >= 321) & (obs.positions_bp < 961)
    assert obs.ad.shape == (2, 128, 2) and not set(obs.samples) & {"recipient", "donor", "peer"}
    assert not truth.alleles[0].any() and truth.alleles[1].all()
    assert not truth.present[0, inside].any() and truth.present[0, ~inside].all()
    assert not obs.ad[0, inside, 0].any() and not obs.ad[1, :, 0].any()
    # Independent sites. Each surviving donor copy has mean 50 reads,
    # including the ALT inside recipient deletions. Allow six Poisson SD.
    for hits in (obs.ad[0, ~inside, 0], obs.ad[0, inside, 1], obs.ad[0, ~inside, 1]):
        mean = 50 * len(hits)
        assert abs(hits.sum() - mean) < 6 * np.sqrt(mean)
    options["reads"]["allele_misread"] = 0.4
    changed, _ = _draw(options)
    np.testing.assert_array_equal(changed.ad[0], obs.ad[0])
    assert changed.ad[1, :, 0].any()


def test_injected_cells_protected_from_own_misreads_and_separate_from_truth(tmp_path):
    options = _design(tmp_path, [("A", (0, 0), 1), ("B", (0, 1), 1), ("C", (1, 1), 1)])
    options["reads"].update(injected_outlier_rate=0.4, injected_outlier_pattern="uniform")
    first, truth = _draw(options)
    options["reads"]["allele_misread"] = 0.4
    second, altered = _draw(options)
    original = np.repeat(np.array([[[0, 0]], [[0, 1]], [[1, 1]]]), 128, axis=1)
    np.testing.assert_array_equal(truth.alleles, original)
    np.testing.assert_array_equal(altered.alleles, original)
    mask = truth.reads.replaced
    injected = truth.reads.injected
    np.testing.assert_array_equal(altered.reads.replaced, mask)
    np.testing.assert_array_equal(altered.reads.injected, injected)
    np.testing.assert_array_equal(injected[~mask], original[~mask])
    changed = (injected != original).any(axis=2)
    assert (changed & mask).any() and (~changed & mask).any()
    # At mean depth 100 without base errors, missing an allele of a
    # heterozygote has probability below 2 exp(-50) per cell.
    def dosage(ad):
        assert (ad.sum(axis=2) > 0).all()
        return (ad[:, :, 1] > 0).astype(int) + (ad[:, :, 0] == 0)

    expected = injected.sum(axis=2)
    np.testing.assert_array_equal(dosage(first.ad), expected)
    after = dosage(second.ad)
    np.testing.assert_array_equal(after[mask], expected[mask])
    assert (after[~mask] != expected[~mask]).any()


def test_caller_uses_present_ploidy_and_marks_misses_after_systematic_conversion(tmp_path):
    options = _design(tmp_path, [("A", (0, 1), 1), ("B", (0, 1), 1)])
    options["structure"] = _deletion([0, 3])  # A retains ALT. B retains REF.
    options["artefacts"] = dict(enabled=True, hard_sites=1, hard_miss=1, hom_alt_miss_factor=0,
                                miss=0, stretch_cover=0, balance_dispersion=0,
                                systematic_sites=1, systematic_lo=1, systematic_hi=1)
    obs, truth = _draw(options)
    inside = (obs.positions_bp >= 321) & (obs.positions_bp < 961)
    # Only intact heterozygotes are missed. The hemizygotes differ in
    # truth but both emit ALT after every surviving REF is converted.
    assert truth.reads.systematic.all()
    np.testing.assert_array_equal(truth.reads.missed, np.tile(~inside, (2, 1)))
    assert not obs.ad[:, inside, 0].any() and obs.ad[:, inside, 1].all()
    assert obs.ad[:, ~inside, 0].all() and not obs.ad[:, ~inside, 1].any()


def test_swap_cohort_technologies_while_retaining_one_mixed_library(tmp_path):
    options = _design(tmp_path, [("A", (1, 1), 0), ("B", (1, 1), 0)],
                      children=[("H", "A", "B"), ("S", "B", "A"), ("D", "H", "A")])
    paired = dict(depth=300, read_length_bp=150, fragment_mean_bp=300, fragment_sd_bp=0)
    long = dict(depth=700, long_read_mean_bp=1000, long_read_length_sigma=0, read_quality_mean=10,
                read_quality_sd=0, substitution_share=0, reference_pull=1)
    options["sample_libraries"] = {"H": [paired, long]}
    first, original = _draw(options | dict(cohort_libraries={1: [paired], 2: [long]}))
    second, swapped = _draw(options | dict(cohort_libraries={1: [long], 2: [paired]}))
    assert original.alleles.all() and swapped.alleles.all()
    np.testing.assert_array_equal(first.ad[0], second.ad[0])
    # Noiseless paired reads give ALT. Long reads at Q10 lose 5% to
    # deletions and every survivor is pulled to REF. The contributions
    # add at H. Six Poisson SD even for completely correlated markers.
    expected = np.array([[665, 300], [0, 300], [665, 0]])
    for obs, rates in [(first, expected), (second, expected[[0, 2, 1]])]:
        assert (np.abs(obs.ad.mean(axis=1) - rates) <= 6 * np.sqrt(rates)).all()


def test_chimera_loss_and_conserved_window_reads_act_on_different_sources(tmp_path):
    options = _design(tmp_path, [("A", (0, 0), 1), ("B", (0, 0), 1), ("C", (0, 0), 1)])
    # Every joined piece is too short to map. Only the ordinary quarter
    # survives, up to a Q50 deletion with probability 0.000005.
    options["depth"] = 2000
    options["reads"] = dict(long_read_mean_bp=600, long_read_length_sigma=0,
                            read_quality_mean=50, read_quality_sd=0, substitution_share=0,
                            chimera_share=.75, chimera_min_segment_bp=601, chimera_mismap_share=0.)
    control, truth = _draw(options)
    assert not truth.alleles.any() and not control.ad[:, :, 1].any()
    # Six Poisson SD even with fully correlated marker counts.
    assert abs(control.ad[:, :, 0].mean() - 500) < 6 * np.sqrt(500)
    options["reads"].update(exogenous_read_share=.2, exogenous_window_fraction=1.,
                            exogenous_window_bp=500, exogenous_alt_probability=1.)
    settings = dict(input=dict(kind="simulation", contigs=["a"]), simulation=options)
    root = simulate_to_directory(settings, tmp_path / "draw", cpus=1)
    block, = read_variants(root / "observations.bcf", genetic_map=load_map(None, fallback_cm_per_mb=0))
    private = VerifiedSimulation(root).truth_for(block)
    assert not private["alleles"].any()
    assert (private["exogenous_share"] > 0).all()
    np.testing.assert_array_equal(block.ad[:, :, 0], control.ad[:, :, 0])
    assert block.ad[:, :, 1].sum() > 0


def test_distinct_technologies_share_donor_tables_and_conserved_windows(tmp_path):
    n = 32
    ids = [f"person{i}" for i in range(n)]
    opts = _design(tmp_path, [(s, (i % 2, i % 2), 1) for i, s in enumerate(ids)])
    opts["reads"].update(contamination_samples=ids, contamination_donors=ids[1:] + ids[:1],
                         contamination_shares=[1.] * n, exogenous_read_share=.1,
                         exogenous_window_fraction=1., exogenous_window_bp=10, exogenous_alt_probability=1.)
    opts["sample_libraries"] = {
        s: [dict(depth=100., read_length_bp=80+i, fragment_mean_bp=300., fragment_sd_bp=0.)]
        for i, s in enumerate(ids)
    }
    plan = Experiment(opts, contigs=("a",))
    assert sum(len(m.contamination_shares) for m in plan.reads.models) == n
    np.testing.assert_array_equal(plan.reads.factors.donor, (np.arange(n) + 1) % n)
    np.testing.assert_array_equal(plan.reads.factors.share, np.ones(n))  # explicit shares
    state = plan._prepare("a", 64 << 20)
    paired = [item.external for item in state.reads.extra[1:]]
    assert len(paired) == n
    for field in ("bp", "sites", "allele", "windows", "offsets"):
        assert len({id(getattr(item, field)) for item in paired}) == 1
    obs, _ = plan.draw("a")
    # Even recipients get an ALT-only donor, odd recipients REF-only.
    # The independent external source is ALT throughout.
    assert not obs.ad[::2, :, 0].any() and obs.ad[1::2, :, 0].all()
