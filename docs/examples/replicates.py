"""Count transmission changes among draws with one REF then one ALT read."""

from math import log

from haploom.replicates import run_replicates


def observed_pattern(obs):
    return obs.ad[0].tolist() == [[1, 0], [0, 1]]


def changed(matched, truth):
    first, last = truth.alleles[truth.observed_rows[0], :, 0]
    return int(matched), int(matched and first != last)


def example(cpus=1, *, budget=None):
    """Keep two integer totals and return them only after the entire sweep succeeds."""
    design = dict(
        seed=5027, contig="m", positions_bp=[1, 31], intervals_morgans=[log(1.25) / 2],
        founders={"A": [[0, 1], [0, 1]], "B": [[0, 0], [0, 0]]},
        offspring=[("C", "A", "B")], observed=[("C", "sample", 1)], error_rate=0.1,
    )
    matches = switches = 0

    def record(replicate, summary):
        nonlocal matches, switches
        matched, switched = summary
        matches += matched
        switches += switched

    completed = run_replicates(
        design, range(4096), analyze=observed_pattern, score=changed, emit=record,
        cpus=cpus, memory_bytes=512 << 20, worker_bytes=256 << 20, batch_size=32, timeout_s=30, budget=budget,
    )
    return dict(completed=completed, matches=matches, switches=switches)
