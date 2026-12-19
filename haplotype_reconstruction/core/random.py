"""Name random streams with explicit seeds, generators and draw order.

Count bootstrap keys use default JSON spacing and SHA-256 first eight bytes,
not the canonical digest encoding. Refinement's key is
[span, B, incoming_K, label, kind]; joins use ('join_count', kind, span, K), where
span is the content key of the decision's blocks (RowGeometry.stream_key: no coordinate,
direction or REF/ALT label enters it). Completion folds use a deterministic
content-hash rule, with no random stream. NumPy streams are PCG64. The simulation structure
uses Python's Mersenne Twister seeded by a draw from its master. Callers retain each
generator across its sequence of draws; retries reconstruct it from the same semantic key.

Two naming schemes exist. The streams of STREAMS below are built by ``stream`` from
explicit seeds and indices, and none of their names is hashed into a seed. Thirteen further
simulation streams are built by ``simulation.haplotypes.keyed_stream``, which hashes the
stream name together with its semantic key (SHA-256 of their JSON list) into the entropy
words that follow the realised seed; renaming one of them changes its draws. They are
simulation.stock, simulation.stock.gamete, simulation.source, simulation.sites and
simulation.profile (simulation/stocks.py); simulation.sv, simulation.sv.gamete,
simulation.sv.reads and simulation.sv.collapsed (simulation/structure.py);
simulation.sample_depth and simulation.site_balance (simulation/reads.py);
simulation.artefact.sites and simulation.artefact.sample (simulation/parameters.py).
The generated conventions page lists both sets (docs/generate_conventions.py).
"""

from __future__ import annotations

import hashlib
import json
import os
import random as _stdlib_random
from typing import Any

import numpy as np

__all__ = [
    "STREAMS",
    "bootstrap_seed",
    "realise_seed",
    "stream",
    "structure_stream",
    "child_seeds",
    "read_seeds",
    "resampled_individuals",
]

_UNSET = object()

# Supported stream names; deterministic content-hash folds do not use a stream.
# There are no RandomState or explicitly constructed PCG64 streams.
STREAMS = (
    "assembly.count.bootstrap",  # count_rule/criterion.py: JSON decision key
    "simulation.structure",  # Python MT via structure_stream(master), not stream()
    "simulation.master",  # pedigree.py: cohort/depth then contig then child
    "simulation.child",  # pedigree.py: mother's gamete then father's
    "simulation.founders",  # source.py: SeedSequence child per contig
    "simulation.reads",  # source.py: master producing one seed per contig
    "simulation.contig_reads",  # source.py: worker uses the already drawn seed
    "simulation.sample_reads",  # reads.py: one stream per sample from a seed drawn on the contig stream
    "simulation.read_batch",  # reads.py: a sample's read batches after the first (seed, sample index, batch as key)
    "simulation.sample_region",  # reads.py: one stream per sample for its regional depth factors
    "simulation.injected_outliers",  # injection.py: one stream per sample from the contig's task seed (gate G1i)
    "simulation.sample_misread",  # reads.py: per-allele misread flips, one stream per sample (4.25 item 8 recovery)
    "simulation.exogenous_reads",  # reads.py: a sample's other-species reads on one contig (contig seed, index)
    "simulation.exogenous_level",  # source.py: a sample's genome-wide exogenous share (generating seed, sample id key)
    "simulation.contamination_level",  # reads.py: a library's contamination share and donor (generating seed, id key)
    "simulation.duplicate_level",  # reads.py: a library's PCR duplicate rate (generating seed, sample id key)
    "simulation.library_error",  # reads.py: a library's error factor (generating seed, sample id key)
    "simulation.observation",  # design.py: subsampling after pedigree creation
)

_INDEXED_SALTS: dict[str, int] = {
    "simulation.sample_reads": 4_000_000,
    "simulation.sample_region": 5_000_000,
    "simulation.injected_outliers": 6_000_000,
    "simulation.sample_misread": 6_500_000,
    "simulation.exogenous_reads": 13_000_000,
}

_SAMPLE_KEYED_SALTS: dict[str, int] = {
    "simulation.exogenous_level": 9_000_000,
    "simulation.contamination_level": 10_000_000,
    "simulation.duplicate_level": 11_000_000,
    "simulation.library_error": 12_000_000,
}


def _seed_json_default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return str(value)


def bootstrap_seed(seed_key: Any) -> int:
    """Return the unsigned little-endian 64-bit seed of a JSON decision key.

    Refinement passes [span, B, incoming_K, label, kind]; joins pass
    ('join_count', kind, span, K) through the same stream (span: RowGeometry.stream_key).
    The same key must be reused by every member/refit/shadow of a count decision.
    """
    text = json.dumps(seed_key, sort_keys=True, default=_seed_json_default)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")


def stream(name: str, *, seed: int | None = None, key: Any = _UNSET, index: int = 0) -> np.random.Generator:
    """Construct a named PCG64 stream, without consuming any of its draws.

    ``seed`` is the original integer seed. Count bootstrap accepts its JSON ``key``
    or an already derived ``seed``. Founders take the zero-based contig ``index`` in
    the bound contig order. Missing seeds and unknown names raise ValueError. No
    global state is mutated.
    """
    if name == "simulation.structure":
        raise ValueError("simulation.structure uses structure_stream(master), advancing the original master once")
    if name not in STREAMS:
        raise ValueError(f"unknown random stream {name!r}")
    if name == "assembly.count.bootstrap" and key is not _UNSET:
        if seed is not None:
            raise ValueError("count bootstrap requires either key or seed, not both")
        seed = bootstrap_seed(key)
    if seed is None:
        raise ValueError(f"{name}: a realised seed is required")
    if name == "simulation.reads":
        return np.random.default_rng(seed + 1_000_000)
    if name in _INDEXED_SALTS:
        return np.random.default_rng(np.random.SeedSequence([int(seed), _INDEXED_SALTS[name], int(index)]))
    if name == "simulation.read_batch":
        if key is _UNSET:
            raise ValueError("simulation.read_batch requires the batch number as key")
        return np.random.default_rng(np.random.SeedSequence([int(seed), 7_000_000, int(index), int(key)]))
    if name in _SAMPLE_KEYED_SALTS:
        if key is _UNSET:
            raise ValueError(f"{name} requires the sample identifier as key")
        digest = hashlib.sha256(str(key).encode()).digest()
        words = [int.from_bytes(digest[i : i + 4], "little") for i in range(0, 16, 4)]
        return np.random.default_rng(np.random.SeedSequence([int(seed), _SAMPLE_KEYED_SALTS[name], *words]))
    if name == "simulation.observation":
        return np.random.default_rng(np.random.SeedSequence([int(seed), 3_000_000]))
    if name == "simulation.founders":
        child = np.random.SeedSequence([seed, 2_000_000], spawn_key=(int(index.__index__()),))
        return np.random.default_rng(child)
    return np.random.default_rng(seed)


def structure_stream(master: np.random.Generator) -> _stdlib_random.Random:
    """Draw simulation.structure's MT seed from the master, advancing it exactly once.

    Use for a generated pedigree only. An explicit pedigree starts drawing child
    seeds from the untouched master.
    """
    return _stdlib_random.Random(int(master.integers(0, 2**31)))


def child_seeds(master: np.random.Generator, contigs: int, children: int) -> np.ndarray:
    """Draw int64[C, children] seeds in contig-major order for one cohort/depth."""
    return master.integers(0, 2**63, size=(contigs, children), dtype=np.int64)


def read_seeds(seed: int, contigs: int) -> tuple[int, ...]:
    """Draw one simulation read seed per contig, including already completed contigs."""
    rng = stream("simulation.reads", seed=seed)
    return tuple(int(rng.integers(0, 2**63)) for _ in range(contigs))


def resampled_individuals(seed: int, resamples: int, samples: int) -> np.ndarray:
    """Return int64[R, N] count-bootstrap sample indices in the original draw order."""
    return stream("assembly.count.bootstrap", seed=seed).integers(0, samples, size=(resamples, samples))


def realise_seed(seed: int | None) -> int:
    """Resolve simulation's optional seed once at init from a supplied value or OS entropy.

    init calls realise_seed(configured_seed) once, persists the returned integer in
    the run manifest, and passes it to all science streams and retries. On resume,
    init reads that persisted seed rather than realizing another. Science never
    calls this boundary helper.

    A supplied integer is unchanged; otherwise use eight OS-random bytes interpreted
    little-endian. The stage must bind this value before any work or retry.
    """
    return seed if seed is not None else int.from_bytes(os.urandom(8), "little")
