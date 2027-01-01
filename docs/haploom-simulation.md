# Native simulation settings

Use a single [Experiment](../haploom/experiment.py) for all chromosomes of a cross. It keeps the
same stock pedigrees, selected founders, matings, observed individuals and sample effects across
chromosomes. Recombination, marker placement and sequencing draws vary by chromosome.
The names below are keys of the Python `options` dictionary. Dots denote nested dictionaries.
All probabilities lie in [0, 1] unless a narrower range is given. The [Haploom guide](haploom.md#generate-a-cross-and-evaluate-predictions)
covers commands and file workflows.

For TOML simulations, `--timeout-s` sets the permitted silence in seconds
(default 600). Completed stock offspring and pedigree transmissions renew
only their own chromosome's preparation. A slow chromosome cannot keep a
stalled sibling alive. The same scheduling rule applies to a single CPU.
A split output uses a temporary directory on the destination filesystem
for the private truth and compressed BCF parts. Plan space there for those
parts alongside the finished BCF. Shared memory holds the working arrays.
Resume verifies each completed chromosome before reusing it.

[Sources](#two-ways-to-supply-source-copies) · [Families](#stocks-founders-and-families) ·
[Markers](#marker-selection-for-generated-material) · [Structure](#structural-variation) ·
[Libraries](#assigning-libraries) · [Presets](#presets) ·
[Donors](#donor-mixtures-and-additional-reads) · [Artefacts](#call-set-artefacts)

## A cross with two sequencing technologies

In this example the eight first-generation offspring are hidden. Each of twelve second-generation
offspring contributes one row of allele depths from two libraries, with nominal depths 4× and 2×.

```python
from haploom.experiment import Experiment

options = dict(
    seed=400,
    genome=dict(contigs=["chr1", "chr2"], length_bp=500_000),
    source=dict(kind="coalescent", populations=dict(lake=dict(size=500))),
    stocks=dict(base=dict(population="lake", founders=3, size=3, generations=0)),
    founders=dict(base=3),
    sites=dict(count=128),
    cohorts=[8, 12],
    observe_cohorts=[2],
    cohort_libraries={"2": [
        dict(depth=4, read_length_bp=150),
        dict(depth=2, long_read_mean_bp=3000),
    ]},
)
cross = Experiment(options, replicate=0)
observations, truth = cross.draw("chr1")
```

`observations.ad` has shape **[12, 128, 2]** in this example. Its axes follow the public IDs in
`observations.samples`, marker bp in `observations.positions_bp`, then REF and ALT.
A cell with zero reads has counts `(0, 0)`. Use only the observations and the chosen working map
for blind analysis. Keep `cross` and `truth` private. They include the family, identities, source
alleles, founder paths, events and biological genotypes needed to evaluate the analysis.
A structural absence is distinct from zero depth and from a reference allele.

## Reproducing a draw and setting the map

- `seed` defaults to `400`. Use a nonnegative integer or `"random"` for a fresh seed. Record
  `cross.seed` and the nonnegative `replicate` argument (default `0`). Reuse both with the same
  ordered design, input files and software version to replay it. Vary the replicate for independent
  experiments. Matching the seed across versions does not guarantee identical observations.
- Name unique contigs in order. Use `genome.contigs` or pass `contigs=` to `Experiment`. When
  supplying both, their orders must match. With file templates use the argument alone.
- `generating_map` is optional. Supply a path or a mapping from contig names to paths in the
  [supported formats](haploom.md#genetic-map-distances). At least one name must match.
  Cumulative map positions are in cM. The nonnegative `generating_rate_cm_per_mb` (default `5`)
  covers missing chromosomes and uncovered tails. Interior plateaus retain zero genetic length.
  The generating and analysis maps can differ.

## Two ways to supply source copies

**Generated material** uses `source.kind="coalescent"`. Set `genome.length_bp` to a positive
integer or a dictionary with one length per contig. Each contig spans 1 through its length,
including the part past the last marker. Supply `source.populations`, `stocks` and `sites`.

Each named population has a positive diploid effective `size`. Give each non-root population
a `parent` name and `split_generations`, its nonnegative age of merger into the parent measured
back from the common source generation. Ages cannot decrease towards the root. Omit both
fields on the single root. The structured sequentially Markov coalescent (SMC′) assumes constant
size within each population and no migration. A separate reference copy comes from
`source.reference_population` or the first declared population. REF is the allele on that copy
and can be derived.

**File material** uses `source.kind="file"` and a directory `source.file`. Omit `genome` and
`sites`. Each `CONTIG.npz` contains strictly increasing positive integer `positions` in bp
and exactly one of the following arrays. Brackets show array shapes. The first and last
of the L markers define the simulated span.

| Array | Meaning |
| --- | --- |
| `alleles[H,L]` | Fixed 0 or 1. By default `source.unknown="error"` rejects −1. Set `"draw"` for independent fair draws at unknown cells. `"refuse"` also rejects them. |
| `allele_probabilities[H,L,2]` | Finite nonnegative REF and ALT masses with a positive total. The larger mass wins. Exact ties draw fair bits. |

`H` is a positive even number of source copies. Pair rows 0 and 1, then 2 and 3, and so on.
Use the same copy order on every contig. Marker counts `L` can differ and must each be positive.
An optional UTF-8 `haplotypes.tsv` has columns `haplotype`, `individual`, `population` with one
complete row per copy. Paired rows must name the same individual. Without stocks the pairs are
the cross founders in order. With stocks, arrange generation-zero pairs in stock declaration
order and match each population to its stock.

## Stocks, founders and families

Each entry of `stocks` has a source `population`, `founders` diploid individuals at generation
zero, `size` in each later generation and `generations` random-mating rounds (default `0`).
Both sizes must be integers of at least two, even for zero rounds. A child draws two distinct
previous-generation individuals uniformly. Stock gametes recombine without new mutations.
Stocks of different ages share the same source clock, an approximation for short stock
histories relative to population coalescence times.

Cross founders are **whole individuals** sampled without replacement from each stock's last
generation. With zero rounds the available count is `founders`, otherwise `size`. Two stocks
starting with 30 diploids each have 120 source copies. Taking 18 and 8 diploids for the cross
gives 52 founder copies. One founder copy can carry several source IDs along its length.

| Random cross setting | Default and meaning |
| --- | --- |
| `founders` | Supply a mapping of stock names to positive diploid counts when stocks are present. Selection follows stock declaration order. Without stocks omit it. A random cross needs at least two founders. |
| `cohorts` | `[20, 100, 200]`. Each size is an integer ≥2. Cohort 1 takes two distinct random founders per child. Later cohorts normally draw two distinct members of the preceding cohort. |
| `backcross_fraction`, `backcross_start_cohort` | `0`, `3`. Starting at the specified cohort (≥2), this probability replaces the second parent with a uniformly chosen actual parent of the first. |
| `observe_cohorts`, `observed_fraction` | `[]` selects all offspring cohorts. Otherwise list unique eligible cohort numbers starting at 1. Sample the fraction (default `1`) across the pooled eligible individuals without replacement, rounding the count down. Decimal fractions use their displayed values. An explicit Python Fraction keeps its exact ratio for this selection. Retain at least three in pedigree order. |

For **explicit matings**, supply `pedigree` as a UTF-8 TSV path. Omit random mating, observation
and founder-count settings. Include `sample`, `parent1`, `parent2`, `sex`, `generation` and
`observed` columns in any order. IDs are unique. Put founders first with empty parent fields.
Each later row names two distinct earlier parents in transmission order. Use `1` or `true` for
observed rows, `0` or `false` otherwise. At least one row must be observed. Hidden individuals
can parent multiple offspring and founders can be observed. Sex and generation are descriptive.
Only founders can specify a `stock` column value. It is required with multiple stocks. Without
stocks the founder rows must match the file pairs in number and order.

**Transmission.** Each gamete starts on either parental copy with equal probability. Proposed
exchanges follow a Poisson process of rate one per Morgan. On an ordinary chromosome the
probability of changing copy across distance `d` Morgans is `(1 − exp(−2d))/2`. A marker on a
switch belongs to the segment starting there. Cross `mutation_rate` (default `1e-10`) is the
flip probability per retained biological marker per gamete, independent of bp spacing.
An inherited flip and a new hit at the same marker cancel.

## Marker selection for generated material

Choose exactly one mode in `sites`. Each biological site gets one mutation on a local tree
branch drawn in proportion to its eligible length. With `variant_against="cohort"` (default)
the mutation must separate source copies carried by the cross founders. `"reference"` includes
the reference in this test, allowing differences fixed across the founders.

| Key | Sampling rule per contig |
| --- | --- |
| `count` | Positive integer total, including spurious sites. Draw distinct bp by exponential clocks weighted by profile intensity and eligible branch length. |
| `per_mb` | Expected biological sites per Mb, strictly between 0 and 1,000,000. A common clock threshold sets the expectation. The realised count varies and can be zero. |
| `positions` | Increasing unique 1-based integers, as a list or a whitespace-separated file. The same list must fit every contig. Use `profile="none"`. Positions without an eligible branch are reported as dropped. |

`profile` defaults to `"none"`. With `"cascade"`, multiply lognormal intensities in windows of
10, 100, 1,000, 10,000 and 100,000 bp starting at bp 1. The five nonnegative log-scale SDs
`sigmas` default to `[0.9, 0.6, 0.7, 0.6, 0.45]`. Overlapping exponential masks with mean
`masked_mean_bp` (6,000 bp, minimum 1) give a stationary `masked_fraction` (0.1, below 1).

`spurious_fraction` defaults to 0 and must be below 1. At fraction `s`, reserve the nearest
integer to `s × count` in count mode. Otherwise add the nearest integer to `g × s/(1−s)` for
`g` retained biological sites. Half ties round up. These positions use profile weights alone,
exclude all listed positions and start REF-only on the primary copies. Impossible counts or
density targets at or above eligible capacity raise an error. Plateaus can contain variants.

## Structural variation

Set `structure.enabled` to true or choose `structure.preset="cichlid"`. The model is off by
default. Rates are nonnegative and mean lengths at least 1 bp. Rates govern Poisson
**candidates**. Only intervals that fit and pass the layout rules survive. Small events have
exponential lengths rounded up to whole bp.

| Settings in `structure` | Defaults and units |
| --- | --- |
| `inversion_rate`, `inversion_span_lo`, `inversion_span_hi` | 5/22 candidates per contig. Draw the fraction of the contig uniformly from 0.45 to 0.65. Require 0 < lower ≤ upper < 1. |
| `small_inversion_rate_per_mb`, `small_inversion_mean_bp` | 0 per Mb, 10,000 bp. |
| `misorder_rate_per_mb`, `misorder_mean_bp` | 0.012 per Mb, 500,000 bp. Equally likely reversed, moved or unlinked pieces. |
| `deletion_rate_per_mb`, `deletion_mean_bp` | 40 per Mb, 3,000 bp. |
| `duplication_rate_per_mb`, `duplication_mean_bp` | 5 per Mb, 2,000 bp. `dispersed_fraction` (0.5) selects a random insertion target instead of tandem placement. |
| `carrier_frequency`, `paralog_divergence` | 0.5 carrier probability per file source and polymorphism. Duplicated bases differ from their source at a shared fraction of markers (0.02). |
| `collapsed_fraction`, `collapsed_mean_bp` | 0 (off), 5,000 bp. The target fraction, below 1, sets the candidate count mean to fraction × span / mean length. End clipping and overlap rejection can reduce realised coverage. |
| `collapsed_carrier_frequency`, `collapsed_psv_share` | 1, 0.02. Independent carriage per source copy and segment. At a paralogous sequence variant the extra locus is ALT and the primary copies are forced to REF and flagged spurious. Other extra bases are ancestral. |

**Explicit intervals.** A nonempty `structure.variants` list replaces random layouts on each
named contig. Other contigs still draw random layouts. Collapsed segments are a separate
process. Each record gives `contig`, `kind`, `start`, `end` in **half-open** bp coordinates
`[start, end)`. To include the last base use `end = last + 1`.

- `inversion`, `deletion` and `duplication` accept `carriers`, a list of distinct zero-based
  **source-copy** IDs. An empty or omitted list draws carriers. With generated sources the local
  genealogy sets carriage relative to the reference. Copy changes exclude its ancestral branch.
- `reversed`, `moved` and `unlinked` represent errors in reference order affecting all copies.
  Omit carriers. Give `target` for a moved piece (insert before that bp) or a duplication
  (use `end` for tandem). Carriage follows ancestry at `start`, except duplications use the
  target or the last duplicated bp for tandem copies.
- Keep order changes mutually disjoint and deletions and duplications mutually disjoint.
  Copy changes can lie within an inversion but cannot straddle an order breakpoint. A move must
  target outside itself and other order interiors. Keep a duplication target out of its interior
  and its inherited anchor outside deletions.

During stock and cross meiosis, discard exchanges strictly inside a deletion on either copy.
Suppress odd sets of internal exchanges in a heterozygous inversion. Traverse homozygous
inversions and rearranged segments in physical order. Each unlinked piece starts independently.
Physical exchange counts and changes of parental copy in reference order can therefore differ.

## Assigning libraries

`depth` at the top level defaults to 5 reads per unimpaired site. Depths are nonnegative. `reads`
defines one shared model. Haploom extends the 4.58 controls with different technologies per person and
mixtures within an individual. Resolve each observed person's libraries in the following order.

1. Use `sample_libraries` if it has an entry for the person's **private** ID in `cross.observed`.
2. Otherwise use `cohort_libraries` if it has an entry for the person's cohort number, such as
   `"2"`. Here cohort means ancestry depth. Founders have depth 0 and descendants have one
   plus the larger parental depth. A pedigree's descriptive `generation` value has no effect.
3. Otherwise use the global `reads` model at the top-level `depth`.

Each entry in either mapping is a nonempty list. Each list item requires its own **absolute**
`depth` and inherits the global model. Contributions add. Random offspring IDs start at
`child-0` and count across cohorts before observation selection. In the example above, setting
`options["sample_libraries"] = {"child-8": [dict(depth=10, read_length_bp=150)]}` before
constructing `cross` would replace both libraries for that individual with one paired library.

A list item can override `foreign_read_share` and the [sequencing and mapping controls](#sequencing-and-mapping-controls-in-reads)
except `context_sites` and `heterozygote_alt_probability`. Keep all other settings global.
Each person shares one depth multiplier, error factor, donor, regional variation, cell dispersion
and dropout tract across their libraries. Site factors and context are shared across people.
Call-set artefacts act on the combined counts.

### Presets

`reads.preset` is optional. Explicit settings override preset values, including zeros. All four
presets set `artefacts.balance_dispersion` to zero. None sets the experiment's depth.

| Preset | Main effects |
| --- | --- |
| `short_read_cohort` | Paired 150 bp, 375 ± 150 bp inserts, error 0.0035, quadratic mate bias 0.07, coarse and fine loss fractions 0.42 and 0.10. |
| `long_read_cohort` | Effective mean 3 kb, Phred 22 ± 4, substitution share 0.12, context fraction 0.2, quadratic bias 0.0005 within 200 bp, pull 0.007 and uniform bleed 0.01. |
| `realistic` | Paired 150 bp, error 0.00002, quadratic mate bias 0.02, loss fractions 0.30 and 0.05. Enables missed calls, systematic errors, structure and collapsed segments with target fraction 0.055 and carriage 0.8. |
| `realistic_long_reads` | Long cohort geometry and error model, loss fractions 0.30 and 0.15, missed calls, systematic errors and structure. Collapsed segments remain off. |

Both realistic presets request `site_filter="on"` and `sample_filter="on"` as analysis
defaults. Explicit analysis quality settings take precedence on export. These filters do not
remove markers from the generated truth. Use `haploom.libraries.preset(name)` to inspect the
exact preset overrides. The profiles describe particular calibration designs. Equal nominal
depths need not give equal realised coverage or error rates.

### Sequencing and mapping controls in `reads`

Use one geometry per library. Switching from paired to long requires `read_length_bp=0`.
Clear `long_read_mean_bp` and `reference_bias_window_bp` when switching to paired. Reset
any other inherited settings incompatible with the new geometry.

| Setting and default | Meaning |
| --- | --- |
| `read_length_bp=0`, `long_read_mean_bp=0` | Two zeros select independent Poisson site counts. A positive integer mate length selects paired fragments. A positive long-read mean selects contiguous reads and must be ≥500 bp. |
| `error_rate=0.02`, `heterozygote_alt_probability=0.5` | Independent sites use ALT probabilities `e`, `p`, `1−e` for genotypes 00, 01, 11. Require 0 ≤ e < 0.5 and 0 < p < 1. Haploom also permits zero error for clean controls. Physical reads require p = 0.5. |
| `fragment_mean_bp=375`, `fragment_sd_bp=150` | Paired insert length is normal with positive mean and nonnegative SD, rounded and clipped to 50 through max(50, ceil(mean + 6 SD) + 1) bp. One copy supplies both mates. Overlap counts once. Each retained base can flip independently on the chosen copy, including at heterozygous sites. PCR copies inherit that result and can acquire an additional error. |
| `long_read_length_sigma=0.9` | Natural-log SD of lognormal read length. Log mean is log(arithmetic mean) − σ²/2. Round to bp and clip from 500 through max(501, ceil(exp(log mean + 4σ)) + 1). |
| `read_quality_mean=20`, `read_quality_sd=4` | One normal Phred Q per long read, clipped to 5–50, with mean parameter in that range. Error probability is 10 raised to −Q/10. Short-read `error_rate` has no effect here. |
| `substitution_share=0.35` | For long-read error probability e and substitution share s, third-base and indel losses have independent probabilities 2es/3 and e(1−s)/2. The ordinary other-allele probability after survival is es/3. |
| `context_sites=0`, `context_factor=10`, `context_convert=0.5` | At this fraction of sites choose a run-extending allele fairly. Its extra indel risk is the indel probability times the factor and a shared mean-one exponential strength, capped at 1. Convert this share of events to the other allele and lose the rest. |
| `reference_bias=0`, `reference_bias_power=1`, `reference_bias_window_bp=0` | Retain with probability exp(−bias × k^power). Count present ALT bases on the emitting copy over each full mate, or within the inclusive long-read radius of each hit. For a collapsed paralog, intersect that radius with its own segment. Positive long-read bias needs a positive radius. Use positive power and zero radius for paired reads. |
| `reference_pull=0` | Long-read ALT-to-REF probability scaled by the read error relative to its mean, capped at 1. |
| `chimera_share=0`, `chimera_min_segment_bp=500`, `chimera_mismap_share=0` | Split this fraction (<1) of long reads at a random junction. Both pieces share donor and quality. Draw a partner position and copy. Lose pieces shorter than the minimum, or misplace the shorter piece with the specified probability when the whole read is long enough. Misplaced bases are sampled from present markers on that same donor homologue. |
| `uncalled_base_probability=0` | Thin individual REF and ALT hits after mixing in independent and paired libraries. Must be zero for long reads. |

Physical reads have Poisson starts. Each fragment or long-read segment shares its copy and
depth-retention draw across covered markers. Library depth uses expected **distinct** covered
bp per molecule, estimated with 100,000 normal quantiles for variable lengths. The simulator
reports allele counts, without per-read alignments or base qualities.

### Depth and library variation in `reads`

All effects in this table default to zero. Coefficients of variation (CV) and standard deviations
are nonnegative. Physical read windows use the integer quotient `bp // width`, anchored at bp 0.

| Settings | Effect |
| --- | --- |
| `depth_cv` | One genome-wide lognormal factor per observed person, normalised to sample mean one across people. |
| `site_depth_cv`, `site_depth_window_bp` | Mean-one lognormal per site, or per shared physical window at positive width. |
| `region_depth_cv`, `region_depth_window_bp` | Independent mean-one lognormal per person and region. Positive CV requires a positive width. |
| `site_loss_fraction`, `site_loss_fine_fraction`, `site_loss_fine_window_bp` | Impair coarse site windows and fine windows independently at fractions below 1. Fine loss needs positive width. Impaired windows keep a uniform fraction. The mean depth multiplier is `(1−coarse/2)(1−fine/2)`. |
| `count_dispersion` | Gamma multiplier per person and marker with mean one and variance α. With mean μ before the draw, the resulting mixed Poisson count has variance `μ + αμ²`. |
| `dropout_fraction` | Remove one randomly located contiguous run of `floor(L × fraction)` markers per person per chromosome, retaining at least one if available. Compensate depth outside the run by `L/(L−removed)`. Require a fraction below 1. |
| `library_error_sigma` | Log-scale SD (0–3) of a mean-one genome-wide multiplier on short-read errors and systematic conversions. Cap increased rates at the larger of 0.25 and the configured rate. |
| `duplicate_rate` | Paired libraries only. The truth field records the latent paired-library susceptibility even for a person assigned only long reads. Such a person has no applied PCR copies. Multiply the rate (<0.9) by a unit exponential draw per person and clip at 0.9. At realised fraction `d` each primary fragment gains Poisson(`d/(1−d)`) PCR copies sharing its mapping, retention and realised alleles before additional errors. |

### Donor mixtures and additional reads

- `reads.foreign_read_share` (default 0, below 1) chooses another sequenced individual
  uniformly per molecule. It requires physical reads. There is no uniform bleed with one sample.
- `reads.contamination_share` (0) and `reads.contamination_sample_fraction` (1) select one
  donor per affected person for all their libraries and chromosomes. Multiply the share by a
  unit exponential draw and clip at 1. A positive chance of random contamination needs
  at least two sequenced individuals. For a lone library, name a donor explicitly or
  set the contamination probability to zero.
- Alternatively set `reads.contamination_samples` and `reads.contamination_shares` to aligned
  lists of distinct observed private IDs and shares in (0, 1]. Give `reads.contamination_donors`
  in matching order to allow unsequenced pedigree members. Omit that list to draw from other
  sequenced samples. Self-donation is excluded. Set the random share to zero.
  With donor share `s` and bleed `f`, the designated donor supplies `s`, uniform bleed
  supplies `(1−s)f` and own reads supply `(1−s)(1−f)`. Bleed can pick the same donor.
- `reads.exogenous_read_share` (0, below 0.5) and `reads.exogenous_sample_fraction` (1)
  model added reads from another species. Multiply the share by a unit exponential and clip
  at 0.45. This targets a share of mapped read-site observations. Only conserved windows
  (`exogenous_window_fraction=0.03`, `exogenous_window_bp=500`, both positive when active)
  receive them. A site has one fixed external base with `exogenous_alt_probability=0.2`.
  Before PCR and uncalled-base loss, the expected additional depth there is the person's
  nominal depth after sample scaling and expected window losses, times
  `share/(1−share)` divided by the conserved fraction. In a paired library with
  realized duplicate fraction d, the expected number of observations per hit
  is 1/(1−d) for both the external and the primary fragments.

A deleted copy contributes no primary reads. Donor copies follow their own presence.
Ordinary duplications add independent Poisson counts by allele with local depth, dispersion,
dropout and error effects. Collapsed paralogs add counts at half-depth per extra copy with
shared site and regional factors and mapping loss. Their molecules stay inside the segment.
Collapsed and external reads bypass cell dispersion, dropout and sequencing errors. The final
short-read uncalled-base loss can still remove these hits.

## Testing departures from biological truth

Before read generation, `reads.injected_outlier_rate` (r, default 0, below 0.5) replaces selected
cells. The default `reads.injected_outlier_pattern="uniform"` redraws ordered genotypes from
site frequencies across all observed individuals, with fair heterozygote orientation. The mask includes
coincident redraws. Other patterns use these rules.

| Pattern | Change |
| --- | --- |
| `heterogeneous` | About a tenth of private IDs receive rate 10r/1.9 and the rest r/1.9. Require r ≤ 0.19. |
| `clustered` | Start five-marker runs with probability r/5. Runs can overlap and stop at the chromosome end. |
| `misspecified` | Force half the redraws to be heterozygous in expectation. |
| `stretch` | Replace individual homologues from site allele frequencies in overlapping geometric tracts averaging 200 markers. Each homologue has coverage probability `1−sqrt(1−r)`. |

`reads.allele_misread` (0, below 0.5) independently flips each own emitting allele outside
injected cells. This leaves donor alleles, biological truth and the caller's dosage unchanged.

### Call-set artefacts

Enable `artefacts.enabled` or `artefacts.preset="reference_blocks"`. The default is off.
These are the settings under `artefacts` when enabled.

| Setting and default | Meaning |
| --- | --- |
| `balance_dispersion=0.05` | Beta-binomial correlation in [0, 1) for independent-site heterozygotes, separately per emitter before mixing. Set zero with any physical library. |
| `systematic_sites=0.03`, `systematic_lo=0.1`, `systematic_hi=0.4` | At shared error sites choose a conversion probability uniformly between the bounds. After mixing convert REF reads to ALT without changing depth, before missed calls. |
| `hard_sites=0.01`, `hard_miss=0.9` | Shared hard-site probability and additional miss probability there. |
| `stretch_cover=0.03`, `stretch_sites=6`, `stretch_miss=0.8` | Per-person alternating geometric gaps and low-sensitivity runs, starting with a gap. The mean run and implied mean gap must each be at least one marker. |
| `miss=0.012`, `miss_sample_cv=0.5` | Baseline miss probability and CV of a genome-wide mean-one lognormal multiplier. |
| `regions=[]`, `hom_alt_miss_factor=0.02` | Disjoint `contig`, `start`, `end`, `factor` records scale each miss risk by a nonnegative factor in half-open bp intervals. Clip each risk to 1, combine independent causes and multiply the result for all-ALT cells, including single-copy ALT. |
| `block_band=0.5` | Positive relative depth band width. Consecutive missed cells in one logarithmic band report the run's minimum depth as REF and zero ALT. A non-miss breaks the run. |

Only cells with a present ALT allele can be missed. Base errors, missing reads and missed
variant calls are different outcomes. A reported reference block can conceal a biological ALT.

## Observation labels and private records

Generated REF and ALT letters use all twelve ordered pairs of distinct
DNA bases. A dedicated stream depends only on chromosome name and marker
ordinal. Letters are independent of inherited sequence and read errors.
Each encoder can begin at its own ordinal. Output slicing and core count
leave the public letters, allele depths and private REF/ALT coding intact.

In a saved native simulation the private manifest uses version 2. If
the experiment has stocks, `truth/stocks.npz` stores their parent pairs
as signed 32-bit indices. On a verified simulation, `stock_parents(name)`
loads only that stock. Its axes are generation, individual and parent slot.
Each index refers to the preceding generation. The manifest binds the
file and contains its array keys. Use the same version for recovery and
keep the whole `truth` directory separate from inference.

## Array and coordinate limits

Use increasing 1-based integer bp in signed 64-bit range with room for the exclusive end.
Continuous crossover coordinates require bp no greater than 2⁵³. Stock source and parent
indices use signed 32-bit integers. The native simulator accumulates counts and checks total cell depth
in signed 64-bit arithmetic. Each REF and ALT count in `Experiment.draw`, `draw_contigs`
and BCF must fit signed 32 bits. The separate `simulate_cross` control returns 64-bit counts.
BCF also requires signed 32-bit contig lengths and fewer than 2²⁴ samples. An empty retained marker axis is valid for generated material.
