"""rl19: the published family product (family IDs canonicalised as dense ranks by smallest member, membership and
parent/support axes aligned, half-sib table remapped and sorted), its derivation identity (bound contig and sample
orders, parameters, tie reversal, upstream identities), its record codec and its place in the task graph (after all
evidence; with rate_estimate = adopt each contig's discovery, the first map consumer, and initial selection wait for it)."""

import numpy as np
import pytest

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.science.relatedness import run
from haplotype_reconstruction.science.relatedness.parameters import FamilyParameters
from haplotype_reconstruction.science.relatedness.search import FamilyFit, fit
from haplotype_reconstruction.stages.graph import build_graph
from haplotype_reconstruction.stages.relatedness import families_records
from haplotype_reconstruction.stages.relatedness.evidence_pass import EvidenceInput
from tests.methods.relatedness import _builders as B

pytestmark = pytest.mark.method_unit("rl19")


def _empty_terms(n):
    return run.FamilyTerms(tuple(f"s{i}" for i in range(n)), ("c",), np.empty((n, 0, 9)), np.empty((0, 3)),
                           np.empty((n, 0, 3)), (), (0,))


def test_family_ids_are_dense_ranks_by_smallest_member_with_aligned_rows():
    fitted = FamilyFit(
        members=(np.array([4, 5]), np.array([2, 3]), np.array([0, 1])),
        parents=np.array([[1, -1], [3, -1], [5, -1]]),
        member_support=np.linspace(0, 1, 6),
        parent_support=np.array([[0.1, np.nan], [0.2, np.nan], [0.3, np.nan]]),
        half_sib=np.array([[0, 1], [1, 2]]),
        half_sib_gain=np.array([11.0, 22.0]),
        loglik=-5.0,
        sweeps=3,
        converged=True,
    )
    product = run.publish_families(_empty_terms(6), fitted)
    assert product.family.tolist() == [0, 0, 1, 1, 2, 2]
    # family rows follow the new IDs: old family 2 (members 0, 1) is now family 0
    assert product.parents[:, 0].tolist() == [5, 3, 1]
    # copied support values: exact
    np.testing.assert_array_equal(product.parent_support[:, 0], [0.3, 0.2, 0.1])
    np.testing.assert_array_equal(product.member_support, np.linspace(0, 1, 6))
    # old links (0, 1) and (1, 2) become (2, 1) -> (1, 2) and (1, 0) -> (0, 1), sorted by row with their gains
    assert product.half_sib.tolist() == [[0, 1], [1, 2]]
    np.testing.assert_array_equal(product.half_sib_gain, [22.0, 11.0])
    for name in ("family", "parents", "member_support", "parent_support", "half_sib", "half_sib_gain"):
        assert not getattr(product, name).flags.writeable


def test_published_fit_round_trips_through_the_record_codec(rng):
    _, gl, observed, p = B.simulate([None, None, (0, 1), (0, 1), (0, 1), None, None, (5, 6), (5, 6)], 120, rng)
    C, logpi, logpost = B.terms(gl, observed, p)
    terms = run.FamilyTerms(tuple(f"s{i}" for i in range(len(C))), ("c",), C, logpi, logpost, ((0, 120),), (120,),
                            (1.0,))
    product = run.fit_families(terms)
    assert sorted(set(product.family.tolist())) == list(range(len(product.parents)))  # dense IDs
    firsts = [int(np.flatnonzero(product.family == k)[0]) for k in range(len(product.parents))]
    assert firsts == sorted(firsts)  # numbered by smallest member
    adapter = families_records.Adapter()
    payload = adapter.encode(product)
    decoded = adapter.decode(payload)
    for name in ("family", "parents", "member_support", "parent_support", "half_sib", "half_sib_gain"):
        a, b = getattr(product, name), getattr(decoded, name)
        assert a.dtype == b.dtype and not b.flags.writeable
        np.testing.assert_array_equal(a, b)  # stored and read back: exact
    with pytest.raises(InputError):
        adapter.decode({**payload, "schema": 999})


def _inputs(order):
    return tuple(EvidenceInput(c, f"evidence-{c}", ChromosomeGeneticMap(c)) for c in order)


def test_identity_binds_contig_order_samples_parameters_reversal_and_upstream():
    samples = ("a", "b", "c")
    parameters = FamilyParameters()
    base = families_records.identity(_inputs("xyz"), samples, parameters, "obs")
    assert base == families_records.identity(_inputs("xyz"), samples, FamilyParameters(), "obs")
    changed = [
        families_records.identity(_inputs("zyx"), samples, parameters, "obs"),
        families_records.identity(_inputs("xyz"), ("b", "a", "c"), parameters, "obs"),
        families_records.identity(_inputs("xyz"), samples, FamilyParameters(sites_per_morgan=1000.0), "obs"),
        families_records.identity(_inputs("xyz"), samples, FamilyParameters(coldspot_plateau_cap=8), "obs"),
        families_records.identity(_inputs("xyz"), samples, FamilyParameters(max_contig_sites=5000), "obs"),
        families_records.identity(_inputs("xyz"), samples, FamilyParameters(map_free_bp_step=5000.0), "obs"),
        families_records.identity(_inputs("xyz"), samples, parameters, "obs", reverse=True),
        families_records.identity(_inputs("xyz"), samples, parameters, "another-observation"),
        families_records.identity(
            (EvidenceInput("x", "changed", ChromosomeGeneticMap("x")),) + _inputs("yz"), samples, parameters, "obs"
        ),
        families_records.identity(
            (EvidenceInput("x", "evidence-x", ChromosomeGeneticMap("x", default_rate_cm_per_mb=2.0)),)
            + _inputs("yz"), samples, parameters, "obs",
        ),
    ]
    assert base not in changed and len(set(changed)) == len(changed)


def _node(graph, stage, contig=None, round_=None):
    for node in graph.nodes:
        key = node.key
        if key.stage == stage and (contig is None or key.scope == contig) and (round_ is None or key.round == round_):
            return node
    raise AssertionError(f"no {stage} node")


@pytest.mark.parametrize("adopt", [False, True])
def test_gather_follows_all_evidence_and_only_adopt_makes_the_map_consumers_wait(adopt):
    contigs = ("x", "y", "z")
    graph = build_graph(contigs, adopt_rate=adopt)
    relatedness = _node(graph, "relatedness")
    evidence = {d.scope for d in relatedness.dependencies if d.stage == "evidence"}
    assert evidence == set(contigs)
    for c in contigs:
        initial = _node(graph, "selection", c, "initial")
        assert any(d.stage == "relatedness" for d in initial.dependencies) == adopt
        # Discovery prices a change between bins on the working map: with adopt it is the chain's first map consumer.
        discovery = [n for n in graph.nodes if n.key.stage == "discovery" and n.key.scope == c]
        assert discovery and all(any(d.stage == "relatedness" for d in n.dependencies) == adopt for n in discovery)
