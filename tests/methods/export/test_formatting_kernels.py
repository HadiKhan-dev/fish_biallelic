"""B-122: direct kernel coverage for outputs.export.formatting (sample_lines, sample_line_bytes, block_cuts)."""

from __future__ import annotations

import numpy as np

from haplotype_reconstruction.outputs.export import formatting as fmt


def _assert_no_undeclared_overloads(*kernels):
    for fn in kernels:
        declared = set(fn.kernel_declaration.overloads)
        compiled = set(fn.overloads)
        assert compiled.issubset(declared), f"{fn.__name__} compiled undeclared overloads: {compiled - declared}"


def _encode(a: int, b: int) -> int:
    return 3 * (a + 1) + (b + 1)


def test_sample_lines_phased_unphased_hom_missing_filtered_and_int32_ps_overflow():
    # 4 records (3 kept, 1 filtered in the middle) across 3 samples.
    prefixes = [
        b"c1\t100\t.\tA\tC\t.\tPASS\t.\tGT:PS\t",
        b"c1\t200\t.\tG\tT\t.\tr1\t.\tGT:PS\t",  # filtered -> kept=False -> all ./.:. without advancing column
        b"c1\t300\t.\tC\tA\t.\tPASS\t.\tGT:PS\t",
        b"c1\t400\t.\tT\tG\t.\tPASS\t.\tGT:PS\t",
    ]
    joined = b"".join(prefixes)
    # Read-only uint8 prefix buffer matches _PREFIX overload exactly.
    prefix_arr = np.frombuffer(joined, dtype=np.uint8)
    assert not prefix_arr.flags.writeable
    prefix_ends = np.cumsum([len(p) for p in prefixes], dtype=np.int64)
    kept = np.array([True, False, True, True], dtype=np.bool_)

    # Columns correspond to the 3 kept records (rows 0, 2, 3); 3 samples.
    codes = np.array(
        [
            # Sample 0: phased het 1|0 (PS=100), unphased het 1/0 -> sorted 0/1:., phased hom 0|0 (PS=300)
            [_encode(1, 0), _encode(1, 0), _encode(0, 0)],
            # Sample 1: wholly missing -1/-1 WITH non-negative PS (must still emit ./.:. NO :PS!),
            #           unphased half-missing (1, -1) -> sorted ./1:., phased half-missing (1, -1) -> 1|.:300
            [_encode(-1, -1), _encode(1, -1), _encode(1, -1)],
            # Sample 2: unphased hom 1/1:., phased with PS > INT32_MAX (emits 0|1:.), phased hom 1|1 (PS=0)
            [_encode(1, 1), _encode(0, 1), _encode(1, 1)],
        ],
        dtype=np.int64,
    )
    phase_sets = np.array(
        [
            [100, -1, 300],
            [100, -1, 300],
            [-1, 2147483648, 0],
        ],
        dtype=np.int64,
    )

    cap = fmt.sample_line_bytes(len(joined), len(prefixes), codes.shape[0])
    out = np.empty(cap, dtype=np.uint8)
    line_ends = np.empty(len(prefixes), dtype=np.int64)
    written = fmt.sample_lines(prefix_arr, prefix_ends, kept, codes, phase_sets, out, line_ends)

    assert written <= cap
    assert int(line_ends[-1]) == written
    text = bytes(out[:written]).decode("ascii")
    lines = text.splitlines()
    assert len(lines) == 4
    # Record 0 (kept, col 0): 1|0:100, ./.:. (missing has NO :PS even though phase_sets[1,0]=100), 1/1:.
    assert lines[0] == "c1\t100\t.\tA\tC\t.\tPASS\t.\tGT:PS\t1|0:100\t./.:.\t1/1:."
    # Record 1 (filtered, kept=False): all ./.:.
    assert lines[1] == "c1\t200\t.\tG\tT\t.\tr1\t.\tGT:PS\t./.:.\t./.:.\t./.:."
    # Record 2 (kept, col 1): 0/1:. (unphased sorted), ./1:. (missing first), 0|1:. (PS > INT32_MAX -> missing PS)
    assert lines[2] == "c1\t300\t.\tC\tA\t.\tPASS\t.\tGT:PS\t0/1:.\t./1:.\t0|1:."
    # Record 3 (kept, col 2): 0|0:300, 1|.:300, 1|1:0
    assert lines[3] == "c1\t400\t.\tT\tG\t.\tPASS\t.\tGT:PS\t0|0:300\t1|.:300\t1|1:0"

    # Line ends accurately slice each record including its trailing newline.
    prev = 0
    for idx, end in enumerate(line_ends.tolist()):
        assert bytes(out[prev:end]).decode("ascii") == lines[idx] + "\n"
        prev = end

    _assert_no_undeclared_overloads(fmt.sample_lines)


def test_block_cuts_flush_exact_fill_oversized_and_initial_offset():
    # Line sizes: [40, 30, 50, 120, 20] with block=100, initial offset=0:
    # row 0 (+40 -> 40)
    # row 1 (+30 -> 70)
    # row 2 (+50 > 100 -> flush at 70, current=50)
    # row 3 (+120 > 100 -> flush at 120, current=120 % 100 = 20)
    # row 4 (+20 -> 40)
    sizes = np.array([40, 30, 50, 120, 20], dtype=np.int64)
    line_ends = np.cumsum(sizes, dtype=np.int64)
    cuts = np.empty(len(sizes), dtype=np.int64)
    count, rem = fmt.block_cuts(line_ends, np.int64(0), np.int64(100), cuts)
    assert count == 2
    assert cuts[:count].tolist() == [70, 120]
    assert rem == 40

    # Non-zero initial offset=80 and exact block fill:
    # row 0 (+20 -> 100 -> exact fill -> rem=0, no cut before row 0)
    # row 1 (+60 -> 60)
    # row 2 (+50 > 100 -> flush at 80, rem=50)
    line_ends2 = np.cumsum([20, 60, 50], dtype=np.int64)
    cuts2 = np.empty(3, dtype=np.int64)
    count2, rem2 = fmt.block_cuts(line_ends2, np.int64(80), np.int64(100), cuts2)
    assert count2 == 1
    assert cuts2[:count2].tolist() == [80]
    assert rem2 == 50

    _assert_no_undeclared_overloads(fmt.block_cuts)
