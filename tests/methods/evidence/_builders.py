"""Small synthetic inputs for the evidence method-unit tests (docs/methods/evidence.md).

Everything here is built from fixed seeds by the caller's generator; nothing reads truth back from the package.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def simulate_counts(
    rng,
    n_samples: int = 24,
    n_sites: int = 1500,
    *,
    depth: float = 6.0,
    error: float = 0.01,
    balance: float = 0.5,
    spacing: int = 300,
    depth_factors=None,
    frequencies=None,
):
    """(positions int64[L], counts int32[N, L, 2], genotypes int8[N, L]) of a clean cohort.

    Genotypes are drawn independently per sample from per-site ALT frequencies (Hardy-Weinberg), depths are Poisson
    with mean ``depth`` times the sample's depth factor, ALT reads are binomial with probability ``error`` (REF/REF),
    ``balance`` (REF/ALT) or ``1 - error`` (ALT/ALT). Positions are strictly increasing with gaps of 1..2*spacing bp.
    """
    positions = np.cumsum(rng.integers(1, 2 * spacing, size=n_sites)).astype(np.int64) + 1000
    if frequencies is None:
        frequencies = rng.uniform(0.1, 0.9, size=n_sites)
    genotypes = rng.binomial(2, frequencies[None, :], size=(n_samples, n_sites)).astype(np.int8)
    factors = np.ones(n_samples) if depth_factors is None else np.asarray(depth_factors, float)
    total = rng.poisson(depth * factors[:, None], size=(n_samples, n_sites))
    p_alt = np.choose(genotypes, (error, balance, 1.0 - error))
    alt = rng.binomial(total, p_alt)
    counts = np.stack((total - alt, alt), axis=2).astype(np.int32)
    return positions, counts, genotypes


VCF_HEADER = """##fileformat=VCFv4.2
##FILTER=<ID=PASS,Description="All filters passed">
##FILTER=<ID=lowq,Description="Low quality">
##contig=<ID={contig},length={length}>
##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">
##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allelic depths">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t{samples}
"""


def vcf_line(contig, position, ref, alt, cells, *, filter_="PASS", with_ad=True):
    """One VCF record. ``cells`` is a sequence of (gt, ad) per sample; ad is a tuple of depths or None ('.')."""
    if with_ad:
        fmt = "GT:AD"
        values = [f"{gt}:{'.' if ad is None else ','.join(map(str, ad))}" for gt, ad in cells]
    else:
        fmt = "GT"
        values = [f"{gt}" for gt, _ in cells]
    return "\t".join([contig, str(position), ".", ref, alt, "50", filter_, ".", fmt, *values])


def write_vcf(path: Path, contig: str, length: int, samples, lines) -> Path:
    """A bgzip-compressed VCF with a CSI index, written through the htslib linked into cyvcf2 (no extra package).

    ``lines`` are record lines (``vcf_line``) in file order."""
    from cyvcf2 import Writer

    from haplotype_reconstruction.outputs.export.vcf import build_index

    header = VCF_HEADER.format(contig=contig, length=length, samples="\t".join(samples))
    path = Path(path)
    writer = Writer.from_string(str(path), header, mode="wz")
    for line in lines:
        writer.write_record(writer.variant_from_string(line))
    writer.close()
    build_index(path, Path(str(path) + ".csi"), csi=True)
    return path


def counts_lines(contig, positions, counts, refs=None, alts=None):
    """Record lines carrying AD = counts[:, site] (REF, ALT) and an unphased GT consistent with the reads."""
    n_samples, n_sites = counts.shape[:2]
    refs = ["A"] * n_sites if refs is None else refs
    alts = ["C"] * n_sites if alts is None else alts
    lines = []
    for site in range(n_sites):
        cells = []
        for sample in range(n_samples):
            r, a = (int(v) for v in counts[sample, site])
            gt = "./." if r + a == 0 else ("0/0" if a == 0 else ("1/1" if r == 0 else "0/1"))
            cells.append((gt, (r, a)))
        lines.append(vcf_line(contig, int(positions[site]), refs[site], alts[site], cells))
    return lines


def contaminate(rng, counts, sample, fraction, donor_alt):
    """Counts with one library's reads replaced by a mixture: each read comes from a foreign donor with probability
    ``fraction`` (ALT with probability donor_alt[site]), otherwise from the library's own genome (its own ALT read
    fraction at the site). Depths are unchanged."""
    depth = counts[sample].sum(axis=1)
    own_alt = counts[sample, :, 1] / np.maximum(depth, 1)
    out = counts.copy()
    from_donor = rng.binomial(depth, fraction)
    alt = rng.binomial(depth - from_donor, own_alt) + rng.binomial(from_donor, donor_alt)
    out[sample, :, 1] = alt
    out[sample, :, 0] = depth - alt
    return out


def contaminated_cohort(seed=7, n_samples=30, n_sites=3000, depth=10.0, fraction=0.1, sample=3):
    """A cohort in which library ``sample`` carries foreign reads at read fraction ``fraction`` from a donor that is
    ALT-homozygous at the 30 % of sites monomorphic (REF) in the cohort. Returns (positions, counts, monomorphic)."""
    rng = np.random.default_rng(seed)
    frequencies = rng.uniform(0.1, 0.9, size=n_sites)
    monomorphic = rng.random(n_sites) < 0.3
    frequencies[monomorphic] = 0.0
    positions, counts, _ = simulate_counts(rng, n_samples, n_sites, depth=depth, frequencies=frequencies)
    donor_alt = np.where(monomorphic, 0.99, np.where(rng.random(n_sites) < frequencies, 0.99, 0.01))
    return positions, contaminate(rng, counts, sample, fraction, donor_alt), monomorphic


def planted_cohort(seed=3, n_samples=30, n_sites=3000, depth=30.0):
    """A clean deep cohort with five planted artefact classes of 100 sites each: 'deep' (depth x3), 'shallow'
    (depth // 4), 'uneven' (two libraries at five times their depth), 'wrong' (homozygote wrong-allele rate 0.05
    in every sample) and 'skew' (heterozygote ALT fraction 0.2). Returns (positions, counts, genotypes, plants: dict
    of index arrays)."""
    rng = np.random.default_rng(seed)
    positions, counts, genotypes = simulate_counts(rng, n_samples, n_sites, depth=depth)
    chosen = rng.choice(n_sites, size=500, replace=False)
    names = ("deep", "shallow", "uneven", "wrong", "skew")
    plants = {name: np.sort(part) for name, part in zip(names, np.array_split(chosen, 5), strict=True)}
    counts[:, plants["deep"]] *= 3
    counts[:, plants["shallow"]] //= 4
    for site in plants["uneven"]:
        counts[rng.choice(n_samples, size=2, replace=False), site] *= 5
    for name, law in (("wrong", (0.05, 0.5, 0.95)), ("skew", (0.01, 0.2, 0.99))):
        sites = plants[name]
        total = counts[:, sites].sum(axis=2)
        alt = rng.binomial(total, np.choose(genotypes[:, sites], law))
        counts[:, sites, 1] = alt
        counts[:, sites, 0] = total - alt
    return positions, counts, genotypes, plants


def rule(bits, name):
    """bool[L]: the recorded bit of site rule r1..r5 (bit k for rule rk)."""
    return ((np.asarray(bits) >> int(name[1:])) & 1).astype(bool)
