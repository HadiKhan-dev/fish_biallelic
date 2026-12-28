# Local founder discovery and selection

Use Haploom to infer which haplotype sequences explain the observed
allele depths in each marker block. The result includes a local row
count, candidate panels, frequencies, released alleles and uncertainty.
A repeated recombinant can need its own row. Conversely, several
founders can share one local sequence. A row count alone cannot tell
you how many biological founders were in the cross.

## Run the small example

From the checkout root, use the [Linux Python environment](haploom.md#generate-a-cross-and-evaluate-predictions)
and a new output directory. The [example configuration](examples/observed.toml)
reads a [synthetic VCF](examples/observed.vcf) and a [partial map](examples/cross-map.tsv).
It needs no cluster services. Use `--cores 1` if only one CPU is available.

```sh
bin/haploom run docs/examples/observed.toml --output local-study --stop-after discovery --cores 2 --memory-limit 2GiB
bin/haploom status local-study --json
```

The first command writes a JSON receipt to standard output. Check for
`"stage": "discovery"` and `"state": "complete"`. Under `discovery`, each
chromosome's `output` names its own table directory. The top-level
`output` names the depth reports. Use `quality` and `relatedness` for the
other table locations. A completed command exits with status 0.

The three samples are ordered s03, s01, s02. After the
[variant reader and QC](haploom-execution.md#use-a-file-and-a-working-map),
chr2 has two retained SNPs and chr1 has four. Discovery uses one marker
on chr2 and two on chr1. On chr1 the local `sites.tsv` gives
`retained_index` 1 and 3. Match them to `kept_index` in the chr1 quality
table `markers.tsv` to recover **20 and 850 bp**. The marker at 250 bp
has GT but no AD. It supplies no founder evidence. With so little
information even a fitted block can have every allele withheld.

For a larger synthetic cross, run the [paired-read simulation](examples/simulator.toml)
directly through the same analysis. It generates 80 samples and 1,000
markers on each of x and y. Choose a fresh directory for this command.

```sh
bin/haploom run docs/examples/simulator.toml --output simulated-panels --stop-after discovery --cores 2 --memory-limit 2GiB
```

Keep the simulation's truth directory private. To analyze an existing
draw, supply its public package directory in place of the TOML. See
[the public file requirements](haploom-execution.md#a-reproducible-observation-run).
The inference needs allele depths, ordered identifiers and working map
settings. No pedigree, sex or generation labels enter the fit.

## Choose the outlier probability

The automatic pilot estimates the probability that a sample's genotype
at a site is redrawn from the cohort background. This also applies when
only one of the two copies has a named donor. Sequencing error, the probability that a homologue
is missing from the panel, and this genotype outlier rate describe
different events. A fitted rate measures predictive disagreement with
the panel. Missing donors, related samples and systematic read errors
can all raise it. Interpreting the estimate as the fraction of actual
redraws requires a well specified panel and observation model.

1. Haploom uses the configured map to sample blocks across the
   [included chromosomes](haploom-execution.md#choose-chromosomes).
   It includes every block for runs of up to 256 blocks. For larger
   runs, it takes at least 256, targeting one percent of blocks and
   four per chromosome subject to a 512-block ceiling. Physical block
   midpoints and chromosome names determine which blocks enter.
   Within each selected block, it aims to set aside a fifth of the
   active samples.
   Identical or reversed depth profiles stay together. With just one
   profile there is no independent split.
2. A strict fit on the remaining samples predicts the centre of a
   validation sample's block from its ends and the ends from its centre.
   Where a read reach was estimated, nearby observations within that
   reach are excluded from the prediction. Only cells whose prediction
   changes with the rate provide information.
3. Haploom considers two explanations for each validation sample in a
   block. The dictionary can predict that stretch with occasional
   genotype redraws, or the cohort alone can explain the whole
   stretch. The pilot gives these possibilities equal starting weight.
   It multiplies the probabilities of the observed cells within each
   explanation before averaging. A stretch poorly represented by the
   dictionary then has less influence on the rate. Very short stretches
   can give little evidence about which explanation applies.
4. One rate is pooled across the pilot. Family inference uses all
   configured chromosomes. The [early map estimate](haploom-execution.md#conditional-relatedness-and-working-map)
   can adjust the fallback rate when `genetic_map.rate_estimate = "adopt"`.
   Local discovery uses the resulting working distances for uncovered
   chromosomes and tails. Supplied intervals, including plateaus, stay
   fixed. Pilot and final block numbers can therefore differ.

Inspect `relatedness.pilot_source`, `relatedness.pilot_outlier` and
`relatedness.working_rate_cm_per_mb` in the run receipt. The family
`summary.json` has a `pilot` object. For source `discovery`, check
`estimated`, `informative`, `known_mass`, `raw_rate`, `floor`,
`at_lower_bound` and `censored`. The pilot adds up the probability of
two named copies over informative cells to obtain `known_mass`. A redraw
replaces the whole genotype, so even one named partner can provide
information. Two absent copies already have the cohort law. The minimum
working rate is `0.5 / informative`, capped at 0.3. Without informative
evidence, `estimated` is false and the strict working rate is 0.000001.
The fit is continuous. Haploom evaluates the likelihood and slope
at 31 rates and compares the endpoints and interior peaks of a smooth
interpolation on the log-odds scale. A censored estimate reaches the
upper end of the search, where the observations may support even more
mismatch. The two-rate diagnostic, when available, leaves the pooled
rate unchanged. The whole-stretch comparison applies only during
estimation. Family and discovery fits use the resulting cell rate.

To compare a supplied rate on the same upstream evidence, copy through
quality before the pilot and family fit. The example fixes a probability
of 0.001. Choose a value in [0, 1] for your own study.

```sh
bin/haploom copy local-study --through quality --output fixed-rate --cores 1 --memory-limit 2GiB
bin/haploom run fixed-rate --stop-after discovery --outlier-rate 0.001 --cores 2 --memory-limit 2GiB
```

The receipt now reports `pilot_source` as `supplied`. On resume, omit
`--outlier-rate` to keep the saved value. A conflicting value raises an
error. A saved automatic pilot also binds the included chromosomes.

## Read the fitted panels

The [Python reader](../haploom/local_stage.py) verifies a completed
chromosome without rerunning the fit. Run this in a fresh interpreter
from the checkout after the small example.

```python
from haploom.bootstrap import configure
configure()

from haploom.local_stage import panels
from haploom.quality_stage import assessment
from haploom.resources import NodeBudget

budget = NodeBudget.application(1, "2GiB")
with assessment("local-study", "chr1", budget=budget) as (qc, reader):
    positions = qc.positions_bp[qc.kept]

with panels("local-study", "chr1", budget=budget) as result:
    print(result.exposure, result.mass, result.calibration.sites)
    for block in result.blocks:
        print(block.start, block.stop, positions[block.indices].tolist())
        fit = block.selected
        if fit is None or not fit.search.candidates:
            continue
        print(fit.calls.tolist(), fit.marginal_alt().tolist())
        print(fit.search.tied, fit.search.stop, fit.search.omitted)
        for candidate in fit.search.candidates:
            print(len(candidate.panel), candidate.objective, candidate.converged)
```

Keep the fit inside the context for budgeted use. The caller owns
arrays retained after it closes, such as the small position vector
above. To start a managed run from Python use
[`haploom.api.run`](../haploom/api.py) with `stop_after="discovery"`.
The optional Python argument for the outlier probability is `outlier_rate`.

Each chromosome has seven tab-separated tables and a summary. Indices
start at zero. Base positions start at one. Preserve leading zeros when
reading strings of alleles or flags. A blank numeric field means the
quantity is unavailable.

| File | What to inspect |
| --- | --- |
| `blocks.tsv` | One row per block and stage, `initial` or `selected`. The retained interval includes `start` and excludes `stop`. Check `projected`, `status`, active samples, row count, calls, withheld cells, ties and margins. |
| `sites.tsv` | Join `block` and `column` to the retained index. Inspect the two orientation probabilities and the selected site failure weight. |
| `candidates.tsv` | Candidate zero is the printed representative within a block and stage. Compare its score components in natural log units, origin, convergence and competing ties. |
| `rows.tsv` | Each candidate's local row index, frequency conditional on a named copy, proposed binary sequence and allele-loss ambiguity mask. A blank mask means unevaluated. |
| `alleles.tsv` | One cell per representative founder and projected column. A call of 0 means REF, 1 means ALT and −1 means withheld. Inspect agreement, supporters, favourable carrier mass and confidence. |
| `samples.tsv` | Sample indices follow the input order. Check `has_depth` before interpreting the maximum number of unexplained slots. Without depth both slots are unknown. |
| `omissions.tsv` | Counts from recorded screens. These cover some of the proposals the search skipped. Others can also give better explanations. |
| `summary.json` | Projected and retained widths, unexplained copies and exposure, plus held sample-site observations, informative sites and the estimated rate of a founder allele redraw. |

A block with no usable evidence is `uncovered`. An `unresolved` search
has no candidate. A `fitted` block has a proposed dictionary. Inspect
`alleles.tsv` for calls before using its latent rows. A founder number
has meaning only within its candidate, block and stage.

Review `discovery_ambiguity` in the `run` or `report` receipt for
pooled counts on exactly the requested chromosomes. Each stage reports
competitors, ties, disagreement, omissions, stops and the number of
finite score margins. A median of the pooled margins can differ from a
median of the chromosome medians. Each chromosome's `summary.json`
includes its own `ambiguity` counts and definitions.

## Interpret the evidence

[Block boundaries](../haploom/local_blocks.py) depend on genetic distance
and how much dosage information is reproducible at a marker. Imagine
drawing one active sample by its clean weight, then independently drawing
two dosages from its posterior. Haploom computes their mutual information
in nats directly. Missing reads supply the mean dosage distribution.
This gives less weight to weak or uneven evidence. It changes where
blocks end. It leaves the original likelihoods intact.

Only sites with at least five reads across
complete AD pairs enter discovery. The retained interval can span
additional sites. A cut gives each neighboring block a share of the gap
between markers. In units of the 0.25 cM target spacing, a gap of length
`d` adds `d / sqrt(4 + d²)` to each side. This is about half a short
gap and approaches one target spacing for very long gaps. The rule
keeps a marker desert from dominating the choice of block boundaries.
Marker counts break ties. The copying model still uses the full map
distance across skipped sites. Over a zero-distance interval both
ancestral labels stay fixed.

For a fixed candidate, each homologue can keep or redraw its row,
independently conditional on the panel. The working rate is two redraws
per Morgan per copy. A redraw can return to the same row. Both copies
can change across one interval. The [copying calculation](../haploom/local_copy.py)
sums over paths and allows an unexplained copy. One such copy uses the
background allele frequency. Two use the background genotype distribution.

### When markers share reads

Consider a run of twelve REF observations at depth one. If a single
molecule covered all twelve markers, it exposed just one homologue.
A second homologue carrying ALT at every marker is still plausible.

The [ordered calculation](../haploom/local_sweep.py) tracks which
homologue supplied one representative read at a marker. Between
observations, let ρ be the fitted physical overlap at their separation
times the smaller depth divided by the larger depth. The chance of
keeping that homologue is (1+ρ)/2. The other homologue has probability
(1−ρ)/2. This ordering can change even where the genetic map is flat.
Missing sites contribute no observation. When predicting a withheld
region the calculation uses the separation between the remaining
observations and excludes the withheld read counts.

For a heterozygote with count likelihood H, the two orders have
likelihoods H(1+s) and H(1−s). The [read model](../haploom/emissions.py)
derives s from the allele counts, error, balance and dispersion.
A positive s favors a REF first copy. Clean-library weighting and the
genotype outlier calculation attenuate this contrast once each. With
zero overlap, averaging the orders gives the ordinary dosage law.
The same calculation applies to every library and depth.

### How panels compete

[Search](../haploom/local_search.py) explores edits, new rows, merges
and changes of phase. For example, two almost identical rows can hide
a missing partner. For a close pair `x, y` and another row `z`, search
asks which binary row `w` best preserves the dosage `x + z` when paired
with `y`. At each site it takes `x` where `x` and `y` differ and `z`
where they agree. The resulting panel still has to win on the data.

For phase changes, the search scores every eligible pair of rows with
shared carriers and at least two differing markers. It tests the two
strongest crossover proposals and three strongest sitewise swaps in
the copying model. Single-marker dosage contrasts guide some nominations.
A separate measure of sample transitions proposes
cuts using the two largest flows. These proposal limits can leave a
better panel unexplored. They apply at every founder count.

A forward pass from equal row frequencies ranks each proposed panel.
It evaluates the path likelihood using the full block. At the last
marker in the canonical order, the two inherited labels give an
estimate of how often each row is used. On a flat genetic map these
posterior counts equal the counts for the entire path. Across a
crossover they can omit a row used near the other end of the block.
They guide the search and can affect which panels it proposes.

The ranking also accounts for row count and sequence content. The sequence model
allows independent founder sequences and an edited copy of a related
sequence. Before edits and outside evidence, the empirical base
distribution retains each marker's cohort ALT frequency. It allows
alleles that tend to occur in the same individuals to occur
together on a proposed row. This reduces the penalty for inheriting a
long stretch of uncommon alleles together.

To score a sequence, average over active samples as possible sources of
that pattern. For each source, calculate the expected ALT fraction from
its dosage likelihood and background. Missing calls keep the background.
Reconcile the average with the cohort frequency by moving the smallest
possible amount of probability from the more frequent allele in excess
to the other. Use equal contributions from that source and the cohort
at each marker, and average the products over sources. This is an
empirical prior. It cannot identify which chromosome carried an allele
or establish a read observation independently. A prediction from outside
the block multiplies the resulting sequence probability, with the product
normalized over all words. Search and allele assessment share this law.

Haploom fits frequencies iteratively for the leaders at each visited
count, their ties, proposals within ten natural log units of the leading
ranking score, and every supplied panel. Each fit starts from equal
frequencies and accounts for every redraw along the block. The search
checks whether a sequence from another candidate belongs in the best
fitted panel. It ranks substitutions with
one fixed copying pair per sample at the fitted frequencies. The replaced
sequence leaves both partner slots during this calculation. The strongest
nominee competes once as a replacement and once as an additional row,
subject to the same count bounds. Both fits use the full copying model,
including transitions, and re-estimate the frequencies. A poor ranking or
a misleading constant-pair approximation can hide a better solution.
The safeguarded updates can also reach different local maxima. Margins
compare these fitted candidates, either across all panels or across
counts. They give no probability that a panel is correct. Inspect
`omissions.tsv` for proposals that received only a ranking score and for
unvisited counts. Weak or private rows can be missed.

Each sample with observations contributes two exposed copies. Average
its expected unexplained copies over observed sites, then pool across
samples and initial blocks on the chromosome. The working mass is
`(unexplained_copies + 0.5) / (exposed_copies + 1)`. Zero exposure gives
the prior mean of 0.5. Selection refits the leaders at each count and
close alternatives under this pooled mass. It recomputes frequencies
and uncertainty. Calibration separately searches the training samples
from scratch, keeping the validation samples out of panel proposals.
Compare coverage alongside error rates.

### Allele calls and confidence

The [release calculation](../haploom/local_release.py) compares each
allele with its reversal in every carrier of that row, holding the other
bits and fitted frequencies fixed. It also tests joint reversals of
nested groups of rows whose allele changes affect the same samples.
A well resolved unrelated row cannot establish the orientation of this
group. Suppose a diploid has one REF and one ALT copy.
Swapping them together preserves the dosage. Reversing either one in
isolation would turn the genotype into a homozygote. Both one-bit
comparisons can therefore favour the printed sequence while the joint
orientation remains unknown.

For each row, Haploom keeps the weakest support for its printed
direction among the joint reversals it tested. A tie or a better
reversal leaves that direction unresolved. Rows governed by the same
challenge share an orientation. When a smaller group has a stronger
challenge, the remaining rows still inherit the wider comparison.
Their weight then describes the wider reversal. This is a bounded
search and can miss other joint alternatives.

For one cell, `conditional_alt` is the ALT probability in the printed
orientation. With orientation weight m and conditional probability p,
`marginal_alt` is `m p + (1−m)(1−p)`. When combining two named copies,
use a shared reversal within an `orientation_group` and independent
reversals across groups. Read `orientation_probability` in `alleles.tsv`
for each row. The column summaries show the lowest group weight.
A simulation of both homologues from separate marginal probabilities
can erase evidence for heterozygosity. The pilot and calibration first
predict dosage within each tied panel and then average predictions.

A local call needs agreement across tied explanations and at least 0.9
support for the allele after accounting for orientation. Withholding
costs one tenth as much as a wrong local allele. The direct evidence
must also include two favourable carriers by count or expected mass.
One sample gets at most one vote per cell. Its probability of carrying
the row must exceed one half for that vote. A plausible alternative
involving allele loss can leave the cell unresolved.

Selection estimates confidence from held-out samples. It first fits the
training panel without those samples. The same training panel can then
compete under the full-data objective. Its votes never count as extra
observations.

At each marker Haploom compares the training prediction with a model in
which one unknown founder row draws a fresh allele with equal probability
of REF or ALT. All carriers of that row share the draw. For each possible
row it sums over the allele and the shared reversal of its group after
combining the held observations. It averages these likelihoods across
rows and tied panels. Other rows contribute through their marginal
probabilities, an approximation when many carriers share several rows.

The fitted rate is pooled across the chromosome. The per-marker
`selected_failure_probability` is the estimated probability of a single
redraw. If this probability is f and a full-data panel has K rows, each
row has probability f/K of a redraw. The `calibrated_` columns move
toward one half by that fraction. A repeated row draws only once, and
two different rows cannot both redraw at the same marker. The original
local calls stay fixed.

These estimates depend on the QC fit, working map, outlier rate and
pooled unexplained mass. AD counts alone cannot identify the molecules
that carried the reads. If depth is constant throughout a library,
physical overlap may be unresolved. A working overlap of zero then
leaves the observations independent conditional on the inherited
copies. Even with well estimated overlap, a single representative
cannot describe several molecules that each span many markers.
The result can overstate confidence, especially on long reads.
Related samples and omitted alternatives also affect confidence.
A value of 0.9 gives no empirical error guarantee.

## Resume and copy local panels

The standalone `discovery` command accepts an initialized run directory
and returns just the per-chromosome discovery entries. It gathers missing
prerequisites and reuses a compatible family checkpoint. After
[scattering the raw observations](haploom-execution.md#independent-jobs-and-copies),
you can request one chromosome at a time with `--contigs`. Separate
invocations need separate resource grants. The pilot selection and
family fit stay shared. See [which chromosomes are included](haploom-execution.md#choose-chromosomes).

The automatic pilot commits each chosen block to a shared file. The
`relatedness.pilot` status entry lists the total and completed blocks.
A copy through relatedness or discovery preserves that prefix and all its
upstream data. Resuming uses those scores, including completed blocks
without an informative fit. Reports from different family fits require
separate output directories even when their public observations coincide.

Try copying just the saved panel for chr1, inspecting its tables and
continuing the copy on one CPU. Use fresh names for both destinations.

```sh
bin/haploom copy local-study --through discovery --contigs chr1 --output local-copy --cores 1 --memory-limit 2GiB
bin/haploom report local-copy --stage discovery --contigs chr1 --output local-tables --cores 1 --memory-limit 2GiB
bin/haploom discovery local-copy --cores 1 --memory-limit 2GiB
bin/haploom status local-copy --json
```

The copy keeps the entire input and the family fit with its observation
and quality dependencies on both chromosomes. The final discovery step
reuses chr1 and computes chr2. Inspect `reused`, `initial_reused` and
`selected_reused` for each chromosome. Repeating the report command
repairs missing or changed derived files from a complete checkpoint.
Use `local-tables/output_selection.json` to find the current subdirectory
under `local-tables/discovery`. Repeat discovery to restore the run's
own reports. A separate report destination has its own selection.

In JSON status the top-level `state` describes raw observations. Check
`discovery` separately. A chromosome can be `missing`, `partial`,
`complete` or in `error`. Each partial checkpoint reports the planned
`blocks` and committed `initial` and `selected` counts. One writer saves
blocks in order. Calibration must also commit before a chromosome is
complete. Restart from the run directory to finish missing work, even
after copying a committed prefix. For completed panels `tables_current`
refers to the run's own tables. Status checks metadata. Reading the
panels verifies the stored data.

Use [resource limits](haploom-execution.md#resource-and-failure-behaviour)
on every invocation. `--lanes 1` limits concurrent chromosome writers.
Independent blocks within a chromosome can still share the CPU grant.
Allow RAM for family evidence, the active blocks, their candidate panels,
worker processes and the final chromosome result. If the grant cannot
hold one required task, increase the memory allowance within the available
resources and resume. The first call can also need compilation.

## Evaluate a simulated discovery run

Score both complete local fits against the hidden founder sequences with
the same markers and samples that entered the public analysis. The
default evaluates the selected panels. Supply `--stages initial` to
inspect just discovery, `--stages selected` to require selection, or
`--stages all` for both. Use `--contigs` for an included subset.

```sh
bin/haploom evaluate simulated-panels --stages all --output local-scores --cores 2 --memory-limit 2GiB
```

Use the simulated run from the example above and a fresh destination for each evaluation. A native run always uses its own simulation truth.
A fit from a public BCF needs
`--truth PATH` pointing to the corresponding complete simulation package,
even after relocating it. This checks compatibility. If two simulations
produced identical public observations, only the person pairing files
can identify which one generated that BCF. The scorer checks the package, BCF content,
chromosomes, samples, stored evidence and fitted positions. The inference
commands never need this extra truth argument. Automatic selection
(`available` or `all`) records unfinished chromosomes under `skipped`.
An explicit stage requires all requested dictionaries.

* `summary.json` lists every configured chromosome under `configured`,
  those kept for reconstruction under `included` and the scored set
  under `contigs`. A configured chromosome outside `included` was
  excluded. Check `skipped` for missing results in the requested set.
  The summary also records the requested stages, package identities,
  seed, replicate and aggregate rates. A rate without a denominator is null.
* `founders.csv` and `founder_components.csv` give the counts per
  chromosome and per block. Every original simulated marker contributes to
  the truth denominator. A removed site or unmatched truth allele counts
  as missing. Copy counts distinguish absent, single and multiple observed
  homologues after excluding founder deletions. A represented allele can
  still be unidentifiable.
* `founder_matches.csv` includes unassigned rows on both sides and
  zero-based alternative labels. The [objective](../haploom/local_score.py)
  minimizes one-to-one mistakes plus withheld cells. The best independent
  match for each row can hide duplicated or omitted sequences. At equal
  cost the reported assignment prefers more calls and then a conservative
  allocation of mistakes to represented and single-copy cells. The
  alternatives preserve ties in the primary objective.
* Segment labels can switch within a block at a cost of 20 mistakes.
  The split-adjusted score also charges 20 per row at each subsequent
  component. These labels measure local sequence agreement. They do not
  establish a crossover, a biological founder count or an identity shared
  between components.

## Limits of local evidence

The discovery stage stops with independent local panels. An experimental
[numerical interface](../haploom/local.py) accepts supplied
[`LocalContext`](../haploom/local_release.py) predictions keyed by block.
Their producer must exclude the whole target block's observations.
Only independently released outside support can substitute for the
direct carrier requirement. A completion cannot witness itself. Repeated
templates share their probability mass. Continue to
[chromosome assembly](haploom-assembly.md) (`--stop-after assembly`) for
whole-chromosome linking, leave-block-out fixed-slot cavity feedback, founder
count refinement and conservative release; downstream painting, final pedigree
inference and exports remain open.
