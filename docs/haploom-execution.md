# Running, inspecting and resuming experiments

Haploom can create or reopen an experiment, store its observations in
indexed chromosome files, fit read models and publish depth and quality
summaries. By default `run` ends at quality control. Choose
`--stop-after relatedness` for families and the working map,
`--stop-after discovery` for [local founder haplotypes](haploom-discovery.md),
or `--stop-after assembly` for [chromosome-scale assembly](haploom-assembly.md).
The last three stops estimate a genotype outlier probability unless you supply one.
Downstream ancestry painting, final pedigree inference and genotype exports remain open.
Conditional ancestry is available separately on a supplied panel.
`bin/haploom --version` identifies this development build.

## A reproducible observation run

Use the Linux environment described in [the simulation guide](haploom.md#generate-a-cross-and-evaluate-predictions)
with Python 3.14, NumPy, SciPy, Numba, cyvcf2, pysam and threadpoolctl.
Run these commands at the checkout root. Choose a new directory for a
new experiment. The [example design](examples/simulator.toml) contains
80 samples and two chromosomes, x and y, with 1,000 markers each.

```sh
bin/haploom run docs/examples/simulator.toml --output study --cores 2 --memory-limit 2GiB
bin/haploom status study
bin/haploom status study --json
bin/haploom run study --cores 1
```

The first command prints a directory containing `contigs.tsv`,
`samples.tsv`, `sites.tsv` and a receipt. Each file covers the active
selection. Counts distinguish no reported depth, one missing component,
two known zero counts and positive depth. Map distances are in Morgans.
Each tile includes its left gap exactly once, including a zero-length
genetic interval. The last command checks the completed records and writes
zero new markers. A restart can use another CPU or RAM grant.

The default checkpoint root is `study/checkpoints`. For a separate storage
volume give `--checkpoints PATH` at initialization. Keep the path in
`study/storage.json` valid if you relocate the run. The checkpoint root's
`input` directory contains the full simulation package. Keep its `truth`
directory private. To work from a frozen experiment without any access to
private files, pass a directory containing `inference.toml`, `observations.bcf`,
and all referenced working tables as the first argument to `run`. Haploom
imports those public files and builds a fresh CSI index from the copied BCF.
Use the original published file names. For other variant inputs see [inspect](haploom.md#inspect-observed-allele-depths-with-a-working-map).

## Configuration and overrides

The current TOML input schema accepts version 4 or an omitted version.
Use `[run]` for `output`, `checkpoints`, `exclude_contigs` and `stop_after`.
The stops in execution order are `init`, `evidence`, `quality`,
`relatedness`, `discovery` and `assembly`. A run directory can resume at a later stop.
When resuming from the directory, repeat the desired stop and resource
limits on the command line. Set
`cores`, `memory_limit`, `scratch`, `contig_lanes`, `progress_minutes`,
`profile` and `reuse_records` under `[execution]`. Execution paths and
output directories resolve from the working directory. The analysis input
path rules are below. Explicit CLI or Python arguments override TOML
settings. This includes `--no-profile`, an empty `--exclude` and zero
progress minutes. Portable inference packages omit the original execution
settings and clear output paths and stopping instructions.

## Use a file and a working map

Try the [external example](examples/observed.toml). It uses [a synthetic VCF](examples/observed.vcf)
with three samples in their original column order and [a partial map](examples/cross-map.tsv).
Use a new output directory for the first command. Run from the checkout root.

```sh
bin/haploom run docs/examples/observed.toml --output observations --cores 2 --memory-limit 2GiB
bin/haploom status observations --json
bin/haploom run observations --cores 1
```

The first result names the directory with the tables. Expect chr2 then chr1,
two and four retained SNPs respectively. On chr1 the two SNP records at
30 bp are excluded, along with one indel and one multiallelic record.
The low-quality flag at 20 bp does not remove its depths. The gap from 20
to 250 bp is a plateau. The map ends at 750 bp and the last retained marker
is at 850 bp. Those last 100 bp use the 2.5 cM/Mb fallback. The total is
0.0300025 M on chr1. The only gap on chr2 also spans 100 bp and uses
fallback throughout. Its length is 0.0000025 M. Header length for chr2
remains unknown. The second run writes no new markers.

Use this TOML pattern for your own sorted local VCF, compressed VCF or BCF.

```toml
[input]
kind = "vcf"
vcf = "study.vcf.gz"
contigs = ["chr2", "chr1"]

[genetic_map]
file = "study-map.tsv"
rate_cm_per_mb = 2.5
```

Omit `contigs` to keep the declared header order, including scaffolds
with no records. These receive complete empty checkpoints. If you name
contigs explicitly for an external variant file, each must have at least
one record. A contig where every record is excluded can still report
the counts. Supply unique
sample identifiers and integer FORMAT/AD. Ingest accepts one or more
samples. It makes no claim that every study supports pedigree inference.
Use exact chromosome names. Path names resolve relative to the TOML or
the working directory. When both contain different files use an absolute
path. See [the input rules](haploom.md#inspect-observed-allele-depths-with-a-working-map)
and [genetic map](haploom.md#genetic-map-distances) for field interpretation.
Omitting `file` applies the fallback throughout. Its default is 5 cM/Mb.
If any map is supplied it must cover at least one configured name. Once
the study is initialized, even a shard of wholly unmapped chromosomes
uses the study's fallback.

Keep space for the working copy and index in addition to the checkpoints
and tables. Initialization imports the file and the working map into the
run and builds a fresh CSI. It ignores old source indexes. Plain or
ordinary gzip input is compressed into independent BGZF blocks. A BCF
normally stays binary. Only when the indexer reports its generic failure
and a scan proves that a readable, sorted record exceeds the header's CSI
coordinate range does import make a temporary BGZF VCF. Other failures
preserve the original indexing error. The conversion preserves allele
depths, calls and the observation axes. Keep the original for unrelated
floating-point annotations that may be rounded. To resume from the archived input, use
the run directory. Supplying the configuration again also checks original
source bytes, even for changes outside the scientific inputs.

The new columns `dropped_not_snp`, `dropped_multiallelic` and
`dropped_duplicate` in `contigs.tsv` count excluded records. Each
start position belongs to exactly one interval. A checkpoint can include
filtered records beyond its last retained SNP. Status reports the scanned
coordinate separately. Restart uses that coordinate for input and the
previous retained position for the next genetic gap. A saved record can
be read even without the original file.

```python
from haploom.runs import allele_totals, observations

with observations("observations", "chr1") as reader:
    print(reader.samples, reader.dropped)  # ('s03', 's01', 's02'), (1, 1, 2)
    print(reader.read("ad", sites=[0, 2]))

totals = allele_totals("observations", "chr1", [250, 10], samples=["s01", "s03"])
print(totals.ref.tolist(), totals.alt.tolist(), totals.source.tolist())
# [1, 4] [2, 0] ['GT', 'AD']
```

For a committed prefix, pass `partial=True` to `observations`. Read
within the context. The caller owns the arrays it retains. Allele totals
reopen the verified working copy for export. AD contributes its observed
components. At a site with no AD anywhere in the original cohort, count
called GT alleles instead, with zero contributions from missing calls.
Even a measured zero outside the selected samples suppresses this fallback.
Phase separators and leading phase indicators do not affect counts.
A partial genotype such as `./1` contributes one ALT allele. Text and
binary records use the same allele test. The observation checkpoint
never fills missing depths from GT.

## Fitted observations and quality control

The default `run` gathers the included chromosomes once their raw records
are complete. It returns per-contig `quality` entries in input order
and a `flagged_libraries` path for this selection. To fit one included
chromosome, use `run RUN --stop-after quality --contigs chr2` or
`quality RUN --contigs chr2`. This selection applies only to the invocation.
The standalone `quality` command returns these entries under `contigs`.
The standalone `relatedness` command gathers all configured chromosomes
and returns the family receipt.

Each chromosome's QC entry includes
the input, retained and discovery marker counts, calibration status, number
of flagged libraries, product directory and reuse decisions. To work from
completed observations on just one chromosome, run

```sh
bin/haploom quality observations --contigs chr1 --cores 2
```

The following options belong to the input TOML.

```toml
[quality]
site_filter = "auto"
sample_filter = "auto"
read_calibration = true
```

Both filters accept `"auto"`, `"on"` or `"off"`. Auto enables the filters
on file input. Native simulations resolve defaults before publication.
The realistic presets enable filters and the other native defaults turn
them off. An explicit auto on a native design selects off. Reopening the
published observations uses their frozen choices. To change a scientific
setting, start a separate run.

Removing sites requires at least 1,000 markers with depth exposure on
that chromosome. Short scaffolds keep all sites through this screen.
When site filtering is enabled, a depth cluster can still give these
markers a continuous `extra_copy_weight`. Disabling the site filter also
disables this depth calculation. Check `site_applied` and `site_reason`
in the chromosome receipt before interpreting a zero flag count.

The first four rules
use total depth, variation between samples, unexpected reads in apparent
homozygotes and imbalance in apparent heterozygotes. The fifth considers
expected support for the two less frequent genotypes combined. A site
where every sample is heterozygous can therefore have no support outside
the most frequent genotype. Two expected samples suffice. The comparison
treats differences below the dosage solver’s resolution as equality. Library QC needs an applicable
site screen. It combines private observations with a fitted error model
and physical read overlap. Low support can leave a test unavailable.
If you request sample filtering with site filtering off or too few exposed
markers, no libraries are downweighted. The chromosome summary and the
library table both report the reason. Enable both filters to request both
checks on a simulation whose preset leaves them off.
The r3 center is the estimated wrong-read fraction at zero heterozygote exposure. Reported power limits are
working forecasts for 80% detection with fitted nuisance parameters fixed.
The tested amplitude includes the baseline wrong-read contribution.
The corresponding read fraction is twice the tested amplitude for related
donors and the amplitude itself for fixed divergent differences. A cap
means no crossing of the power target on the tested grid.
A flag marks an unusual library on this chromosome. It does not identify
a donor, a parent or an inherited region. A continuous weight changes
founder evidence and carrier support. All samples retain their raw counts.

Rules 1 through 3 estimate ordinary variation from the same cluster
of sites in total depth and between-library dispersion. The fit starts
at the densest range on each noise scale and gives more weight to
observations near the fitted center. Rule 1 checks both tails
of total depth. Rule 2 checks high dispersion. Each uses its own
marginal width, allowing for correlation in the fit. If many sites
share a technical problem they may dominate that population. A broad
loss in coverage may then go undetected. If the fit fails to converge,
the report marks these three rules unavailable.

### Reliability of founder evidence

With `read_calibration = true`, Haploom estimates how often retained
markers show more variation in their allele counts than the ordinary
read model predicts. This runs on short and long chromosomes alike.
The resulting `marker_incidence` in the chromosome receipt and
`summary.tsv` estimates how prevalent such markers are. The weight for
an individual observation also depends on its counts and the other
libraries at that marker. A zero incidence preserves the existing
likelihoods. It can indicate insufficient information, especially at
low depth, and does not establish that the markers are free of errors.
With read calibration disabled, this adjustment is off.

The [discovery calculation](haploom-discovery.md#how-much-to-trust-a-marker)
uses this estimate for founder likelihoods. It preserves the raw
genotype likelihoods and the marker list. The depth estimate below
enters the ordinary count model before Haploom tests for residual
discordance.

### When several copies map to one region

A site with unusually high total depth can signal reads from another
genomic copy. Nearby sites can have ordinary depth and still include
some of those reads. Otherwise a repeated ALT contribution can look
like a new founder. Read the two summaries together.

* When the exclusion screen applies, `rules.tsv` reports `context_cut`
  for r1. This is the absolute displacement
  from the fitted center that defines the largest tail with at most
  1% expected clean observations.
  The removal threshold `cut` also limits the estimated number of
  clean losses to one per chromosome. These are model estimates.
  The bounds need not hold under a misspecified depth distribution.
* In `markers.tsv`, `extra_copy_weight` measures local support for
  additional reads. The fit counts upper-tail observations among up to
  seven original markers on either side. It excludes the marker itself,
  skips unavailable measurements and stops at the chromosome ends.
  This short range limits the spread of a warning into adjacent clean
  sequence. The physical distance varies with marker density.

The [regional calculation](../haploom/site_quality.py) compares the
ordinary chance of an upper-tail observation with a model that allows
a local excess. The ordinary chance includes isolated spikes. Among
markers with a depth measurement and no upper-tail neighbour, count
the upper-tail markers and add half a count. Divide by the number
examined plus one. This is the predictive proportion under a
Beta(½,½) prior. Use the larger of this proportion and the fitted
normal upper-tail probability. Otherwise a few isolated spikes can
make ordinary coverage nearby look like a repeated copy.

The local model averages over the unknown excess rate using a
Beta(½,½) distribution and fits the prevalence of affected windows
on the chromosome. The weight is the model's probability that at
least one neighbouring high observation came from the excess process.
No neighbouring high observation gives zero weight. A blank means
that there was no supported regional correction. Windows overlap.
High capture efficiency can mimic extra copies, and a rate estimated
from depth alone cannot identify a duplication.

The [read likelihood](../haploom/emissions.py) uses that weight to
allow one unassigned copy with equal chances of REF and ALT alongside
the two inherited copies. It averages the likelihoods before applying
library weights and the genotype outlier model. A singleton ALT among
three copies has read fraction (1+e)/3 for error rate e. A singleton
REF gives the complementary fraction. Both use the fitted dispersion.
The reported genotypes and the copying paths remain diploid.

This is a sensitivity adjustment. It approximates library contributions
separately, so an extra allele shared across many carriers or many
markers can still look too convincing. It does not reconstruct the
additional copy or determine whether it is shared. Treat the retained
calls inside suspect regions cautiously, particularly on long reads.

### Calibrating the read evidence

QC reads independent marker tiles under the node's shared CPU and
memory budget. The coordinator assigns physical windows before workers
read their counts and combines the returned statistics in marker order.
A chromosome awaiting RAM can wait while another makes progress. A
stalled reader still has its own timeout.

The first QC job compares each library's signed counts across all
configured chromosomes. It reads staged observations for the chromosomes
in that job and the frozen VCF or BCF for the others. It tests the first
stripe before requesting more workers. Distinct columns cannot become
identical later. Possible copies must still match at every marker,
even when the evidence for copying is strong. Every library contributes
to the depth comparison while any possible copy needs that evidence.
See [how copies are weighted](haploom-discovery.md#estimating-overlap).

The observation header records how many complete allele-depth pairs
exceed 32 reads. This bounds extra storage for sparse histogram entries.
The controller subsequently uses the number of distinct deep count
pairs after screening. All depths contribute to the same likelihood.
This development build writes HLOBS004. Rebuild the observation stage
from the source when starting from an older development format.

For the initial dosage weights, Haploom estimates a single working error
rate from second and fourth read-sign moments across the chromosome.
Their ratio cancels the homozygote fraction under balanced heterozygotes
and independent reads. Weak information shrinks the estimate toward the
2% prior. Skew and correlated errors can bias this approximation. The
carrier recount uses the same estimate after library weighting.
The `classifier_error` in `summary.tsv` and `rules.tsv` records this working
rate. The separate `site_error` uses the retained sites for library QC.

Rule 3 pools both homozygote directions over at least 1,000 sites
with expected depth of at least one in either homozygote. The depth
fit supplies continuous weights for the baseline. Uncertain
heterozygotes can contribute apparent errors.
For each direction let x be the expected heterozygous read depth divided
by the combined depth in heterozygotes and that homozygote. The square
root of the expected error fraction changes linearly with x between the
square roots of `center` and `leakage_limit`. The fit minimizes the weighted
sum of √(1 + r²) − 1 where r is twice the difference between square roots
of predicted and observed wrong counts. The weights come from the depth
fit. The Jeffreys mean for zero errors at the median exposure sets the lower
limit. This empirical adjustment has no claim to identify a physical
sequencing error or the source of imbalance. The rule tests excess
misreads separately in each homozygote and combines their positive
binomial deviances into one site score. A one-sided normal tail with
one exposed direction and its two-dimensional counterpart with both
give a common scale. The null is approximate because the genotype
weights come from the same observations. None of these
flags identifies a biological cause by itself.

The library screen needs an estimate of ordinary error and the range
of heterozygote balance among retained sites. It averages products of
read signs, +1 for one allele and −1 for the other, over distinct
reads. A pair of disjoint triples can come from two libraries with
three reads each or one library with six. Each pair of libraries
receives the product of its depths as weight. This also gives a
private heterozygote a chance to inform the fit. Correlated errors,
heterogeneous library laws and within-site reversal of the direction of
bias can distort these estimates. When the two dosage classes cannot
be separated, the affected library tests remain unavailable.

Error and heterozygote balance are continuous fits. For example, 1.99%
is an admissible error rate. Weak regularization adds half an expected
wrong read per 25 observations, centered on 2%. Evidence from held-out
physical stretches blends supported models. A maximum training depth
below four cannot separate both error and heterozygosity in the folded
count model. Failed or unsupported fits have a stated reason. The fixed
law, also used with calibration off, is binomial with 2% error and equal
heterozygote fractions. Only complete positive-depth pairs provide
genotype evidence. Missing components stay missing in the raw data.

The fit uses counts folded over the two possible allele orientations.
Haploom first fits the binomial models. Where possible a model with
dispersion starts at the fit with the same balance and library
assumptions. A model with an incorrect balance can otherwise explain
the discrepancy as extra variation. To check for a second peak away
from zero dispersion, the initializer doubles the excess variance
in steps and compares the same penalized likelihood. For depth d and
dispersion ρ, the variance multiplier is 1 + (d−1)ρ. The trial values
only choose a starting point.

A damped Newton solve updates continuous parameters. It solves the
small system for each library conditional on the shared parameters,
combines the resulting shared equations and substitutes the solution
back into each library. This avoids a dense matrix over samples.
A proposed step must pass a likelihood check, including at termination.
Several local maxima can still exist. Inspect the held-out predictions,
call coverage and convergence together when comparing fits.

Each per-chromosome directory contains eight UTF-8 tab-separated tables.
Indices are zero-based on the named axis and positions are one-based bp.
Blank fields indicate unavailable results.

| Table | Interpretation |
| --- | --- |
| `summary.tsv` | Original, retained and discovery counts, exclusions, reasons for skipped fits and the fitted `marker_incidence` for founder evidence |
| `markers.tsv` | Original positions, axis indices, flags, information, dosage frequencies, strict-majority export support and map gaps |
| `rules.tsv` | Applicability, fitted cutoffs, overlaps and unique removals |
| `libraries.tsv` | Input sample order, private-read scores, clean weights, conditional power limits, curve estimates and fitted read parameters |
| `segments.tsv` | Candidate private regions and shared events with optional partners |
| `read_models.tsv` | Fit status, iterations, predictive weights and paired score differences |
| `calibration.tsv` | Scores and exposure for each occupied calibration stretch |
| `dependence.tsv` | Signed overlap contrasts, conditional uncertainty and working QC weights by physical distance |

The flag summary lists only libraries flagged on at least one selected
chromosome. It has a header when no flags were raised. Its maximum
amplitude describes private alleles among the flagged tests. It is
distinct from a fraction of foreign reads. The signed overlap estimates
can be confounded by varying or unusually regular depth. A positive
working reach is a model-based diagnostic. Haploom estimates the expected depth variation of each library first.
Dividing each squared depth contrast by that scale puts the measurements
in comparable units before estimating overlap by distance. The scale
is recorded in the increment_scale column. Both estimates use the
same pooling rule, giving more weight to the individual library when
between-library differences exceed sampling noise. Shared estimates
can spread one chance fluctuation to many rows. A conservative variance
floor allows for uncertainty about how different the libraries are.
This approximation can miss a genuine weak long-range signal. A library
needs positive overlap of its own at a distance before a weight can
apply there, including any additional reach used by QC.

Read a small interval or stream an entire chromosome in retained order.

```python
from haploom.bootstrap import configure
configure()
from haploom.quality_stage import assessment, evidence_tiles
from haploom.resources import NodeBudget

budget = NodeBudget.application(2, "2GiB")
with assessment("observations", "chr1", budget=budget) as (fit, reader):
    tile = fit.tile(reader, 0, len(fit.kept))
    one_person_log_probabilities = fit.predict(tile.ad, coding=tile.coding, original=tile.original)
    original_depth = fit.restore(fit.depth, missing=-1)

with evidence_tiles("study", "x", budget=budget) as (fit, reader, tiles):
    for tile in tiles:
        print(tile.original[0], tile.observed.sum())
```

Use smaller slices for large intervals. Only the current and pending tiles
are covered by the streaming grant. The caller owns any arrays retained
after advancing. The last axis of a likelihood or probability is ALT
dosage 0, 1, 2. The raw log likelihood has maximum zero. `founder`
includes library weights. `background` excludes each focal sample and
does not assume random mating. `predict` uses the other samples' evidence
on the direction of imbalance for each individual prediction. Multiplying
these predictions across samples would count observations repeatedly.
Use the unconditioned likelihoods for joint analyses.

Model weights use held-out likelihoods of unordered read counts.
Haploom separately learns the direction of the imbalance for each
unordered pair of nucleotides. It leaves out the target's validation
stretch and uses the same direction estimate for all carriers.
The calculation allows a base-pair difference in sequencing error.
It needs information from counts of depth four or greater outside
the target stretch to distinguish this effect from imbalance.
All depths still contribute to the read likelihood.
The independent and shared sign scores in `calibration.tsv` use that
same estimate. Only the shared score uses the other people at that
marker. Their score difference determines how much peer information
enters an individual prediction. The unordered score determines model
weights. For new independent sites, pass the result of
`fit.fit.coding(ref, alt)` with the two aligned base arrays. Bare counts
carry no nucleotide labels, so both directions receive equal weight.

The discovery mask
requires five complete reads across the cohort. Other retained markers
remain available. The [discovery workflow](haploom-discovery.md) estimates
one outlier rate across the included chromosomes and a separate
unexplained-copy probability on each chromosome it reconstructs.

Use `copy --through quality` to include checked assessments with the
observation records. Reports are regenerated at the destination. Changed
or missing derived tables are repaired from the assessment. A truncated
or incompatible assessment raises an error. Copy through evidence to a
new destination to recompute QC from the raw counts. The reuse options
for init and evidence never override the fitted assessment identity.

The combined tie report uses only committed producer tables. A changed
file stamp triggers a content check on the tables that feed this report.
Changing permissions or touching the file does not alter the totals.
If a later stage's content is damaged, run through that stage again to
repair the table before gathering its decisions.

The pooled `quality/decisions.tsv` counts the decisions actually made.
It separates contig rows from selection totals. Equal, positive REF and
ALT read totals on passing sites leave minor-allele orientation unknown.
The carrier comparison counts the final r5 test after any library
reweighting, once per original site, including sites with another flag.
The file gives the numerical band and denominator. An unperformed
comparison contributes no row. Export-only majority ties use a separate
denominator. The read model blends predictions and has no winner-selection
threshold to count.

## Conditional relatedness and working map

After initialization, `relatedness` can prepare or resume the observations,
run missing chromosome assessments, and fit families. It includes every
configured chromosome, even ones in `run.exclude_contigs`. The library flags
still summarize only the included set. On a new family fit the automatic
[pilot](haploom-discovery.md#choose-the-outlier-probability) uses the
included chromosomes. To supply a fixed probability instead, pass
`--outlier-rate` as below. The value 0.001 is illustrative.

```bash
bin/haploom relatedness observations --outlier-rate 0.001 --cores 4 --memory-limit 2GiB
```

Alternatively, initialize and gather in one invocation. Use a new output
directory. A relatedness request completes the configured evidence
dependencies, including an excluded chromosome.

```sh
bin/haploom run docs/examples/observed.toml --output cross --stop-after relatedness --outlier-rate 0.001 --cores 2 --memory-limit 2GiB
bin/haploom copy cross --output cross-copy --contigs chr2
bin/haploom report cross-copy --output cross-tables --cores 2
bin/haploom status cross-copy --json
```

The JSON status separates raw evidence, per-contig quality, joint
relatedness and [discovery progress](haploom-discovery.md#resume-and-copy-local-panels).
`--checkpoints` selects a checkpoint root for inspection.
`bytes` counts the stored fitted file. `array_bytes` totals decoded arrays
alone and excludes Python objects and workspace. Status verifies the frame,
metadata, expected identity and available table receipts. It leaves array
verification to the reader. `tables_current` refers to the run's own reports.
The copy example regenerates tables in a separate destination.

To read the saved result without writing or fitting, omit `outlier` to use
the recorded pilot or supply the expected value. A mismatch raises an error.
The context charges the decoded result to the node budget. Any data you
retain beyond it count against your own memory allowance.

```python
from haploom.family_stage import families

with families("observations", outlier=0.001) as fit:
    print(fit.contigs, len(fit.members), fit.rate.decision)
```

Set `input.source_populations` to 1 (default) or 2 in the initial TOML. The
two-source model infers local ancestry and unsampled parental classes from
the same read data. Either source can be labelled A or B. When sources
separate poorly the labels may be confidently wrong, even with a high
conditional score. Inspect `sources.warnings` before interpreting them.

Family evidence uses retained markers with observations from at least
two samples and a fitted minor allele frequency of at least 5%. A common
grid samples the map with the minimum fitted read overlap range across
libraries. Each library then keeps representatives far enough apart for
its own estimated range. Omitted observations contribute neutral likelihood
while physical positions and map distances stay fixed. A single long-read
library therefore leaves shorter reads in other libraries available.
`assessed` is false when no eligible marker survives selection.

### Family profiles

A technical repeat cannot demonstrate an extra sibling or an additional
meiosis. Fit one role per supported [measurement](haploom-discovery.md#repeated-observations-across-libraries)
before searching either population model or fitting the working rate.
Recover the original ID axis for inspection. Names, generations and the
generating pedigree do not enter the calculation.

Some columns share only part of an assay. A pair can be considered for
one unresolved role when its complete signed counts agree, or the QC
overlap component agrees at a strict majority of the family markers.
The majority describes typical exposure over the panel. A single
incidental overlap on a small chromosome need not group whole genomes.

For N measured profiles, require more than log[1 + N(N−1)/2] nats of
support for shared dosage against a full-sibling alternative. At each
marker sum the likelihoods over zero, one or two shared parental copies,
with full-sibling weights ¼, ½ and ¼. Use the same empirical allele
frequency for each alternative. This composite comparison sets the
resolution of the observation axis. Its score never enters the subsequent
family search. In a chain of compatible pairs, group only profiles that
have the same set of compatible partners including themselves.

Challenge provisional groups with unequal counts on **all retained
markers**, including those absent from the family grid. Compare each
measurement with its peers. Compute the read-pair counts inside
each measurement before taking the peer average at each marker.
Combining the reads first would count pairs between repeated copies
and make the heterozygosity estimate depend on the number of copies.
For equalized library exposures and allele fractions, common Poisson
draws cancel in expectation
from the negative product of REF and ALT count differences. Positive
opposition supports different contributors. Also test for a change in
REF × ALT counts per within-library read pair. Project the opposition
contrast off the latter to account for correlated evidence. Use the sum
of squared standardized contrasts, counting opposition only in the
positive direction. A score above 2 log N, one working comparison per
measured input, prevents pooling the group. The score uses empirical
second moments. It is a diagnostic under a sampling approximation.
Read linkage, low depth and fixed or capped depth can affect its power.

A shared role takes a precision-weighted mean of the log likelihoods
with combined weight at most one. Count the role once for membership,
support, source fitting, linkage and pair denominators. The separate
chromosome-level library precision still governs local discovery.
A shared role means the measurements did not resolve separate
transmissions. Distinct contributors can remain inseparable, especially
in heavily mixed low-depth libraries. Conversely, separate sequencing
of the same individual can create apparently separate relatives without
a measurable overlap of reads.

### Familial evidence and reports

The one-source fit estimates how strongly the sample allele frequencies
should influence the founder prior. It compares the typical and average
agreement of different samples over jointly informative markers. Close
relatives can increase the average. A lower ratio shrinks the frequency
toward one half. The adjustment assumes most comparable pairs are
unrelated and is unreliable under severe depth imbalance or population
structure. It does not alter the frequencies or filters saved by QC.

Use the returned `output` directory for these results.

| File | Interpretation |
| --- | --- |
| `summary.json` | Pilot source, rate and available support, fit, convergence, difference between the two search orders, source warnings and map decision |
| `members.tsv`, `families.tsv` | One member row per ID. The family `profile_index` identifies its role. Family sizes and pair counts use distinct roles. |
| `slots.tsv` | Two slots per family. A `sampled` slot names one ID. A `shared_profile` slot lists a role and leaves the ID blank. A `latent` slot has no sampled role. |
| `half_sib_links.tsv` | Evidence for sharing one unobserved parent across two otherwise separate families |
| `support_units.tsv` | Support intervals on the pooled working map, indexed from zero with an exclusive upper bound |
| `chromosomes.tsv`, `sites.tsv` | Marker counts, read spacing, selected positions, selection-map distances and frequencies |

A sampled relative filling a slot can also be a child, a sibling or a
different close relative. Sharing a suggested relative does not prove
shared parentage. Family evidence is a conditional composite likelihood.
For N profiles, the search uses the Ewens partition prior with concentration
N. For G groups with sizes s, its weight is proportional to N raised to G times the
product of (s − 1)! over groups. The prior odds for
a particular pair belonging to the same group are 1 to N. Joining one
singleton to a group of k costs log(N/k) in the objective. Each sampled
slot separately costs log N. These choices discourage chance links when
many relatives are considered. The fitted group labels and sampled slots
are hypotheses. Discovery receives a separate pilot estimate of the
outlier rate and the working map. It never requires these labels as parents.
The summary reports raw log evidence and the margin between penalized fits.
This is a heuristic search. Convergence means no offered change was
accepted. Occupied slots do not receive an exhaustive replacement search.
Evidence for a relative appearing in several families is conditional in
each family. Shared uncertainty across those uses is approximate.
Likelihood support is the share of genetic length on which the placement
wins with the rest of the grouping held fixed. It can reach one on a single
unit. For a singleton with both parental slots latent, staying alone
competes with joining any other eligible group. The same singleton cannot
serve as its own alternative. A unit with no alternative supplies no vote.
Even unanimous unit support can occur when a sibling was missed. The
score measures a conditional preference, with no calibration as a
probability of correct grouping, direction or stability under refitting.

Use `genetic_map.rate_estimate = "adopt"` to allow a change to the fallback.
The default `"veto"` and explicit `"ignore"` both keep the supplied
rate and report the fitted estimate and its uncertainty as diagnostics.
They pay the cost of fitting this diagnostic.
When chromosomes with and without map files coexist, only the latter
inform this estimate. The chosen cM/Mb rate affects uncovered intervals,
including tails. Distances within supplied knots stay fixed. The
`previous_gap_morgans` column of `sites.tsv` and the weights in
`support_units.tsv` describe the input map for site selection and
grouping, before adoption. Discovery reprojects the retained positions
on the working map before dividing them into blocks.

The early rate describes informative transmissions within the fitted
families. When little genetic material is available, an uncertain parental
genotype can resemble a crossover. The rate fit considers every sibling
pair among up to 65 children with dosage evidence on the chromosomes
used to fit the rate. A child with no such evidence remains in the
family report. It cannot displace an observed sibling from a pair.

For a larger family, Haploom first takes all pairs among the 65 most
informative children. It orders children by the summed log likelihood
range over eligible sites, treating amounts above numerical resolution
as tied once the product of the common likelihood fractions falls below
machine precision. A reproducible shuffle of the observation content
orders ties. Each additional child contributes 32 pairs with earlier
children. These include the 32 most recent additions when available.
The first additions spread their remaining partners evenly over the
original 65. This keeps all earlier pairs when weaker children enter.
There are 64 partners on average and at most 73 for one child.
Changing the order can change the sampled pairs. `families.tsv` records
the number of pairs actually evaluated in `rate_pairs`.

All measured siblings inform parental dosage. For each included pair,
Haploom checks how strongly the other siblings support the same informative parental
dosages with and without the fitted parent information. It discounts
unstable evidence most when supported transmissions span little
genetic material. For each possible sharing state it sums the inheritance
probabilities in log space before applying this discount at every depth.
The individual chromosome diagnostics and combined profile use the same
family mixture and share the assay error and tract parameters across
families. Each chromosome retains its own rate diagnostic.

Physical span counts only where the same sibling pair can inform the
same parental sharing sign, or its joint counterpart, on both sides.
Support changes continuously with the likelihoods. The working
approximation uses the strongest of these three correlated signals per
gap. A marker observed only in parents or a single child cannot add map
exposure by extending the chromosome.

The denominator also reflects how well children inform the rate.
For each child, take the square root of the strongest support for
a gap on any of its sampled pairs, before applying the uncertainty
discount. This bounds each pair's support by the product of its two
child weights. Divide the total pair log likelihood and the total gap
support by the same mean partner weight for that family. This is twice
the sum of weight products over sampled pairs divided by the sum of
child weights, with a minimum divisor of one. For the physical span,
average both ends of each pair over the sum of child weights across
families, counting at least two. A family without observable linkage
adds neither distance nor weight. Adding many very weak observations
can still affect the estimate. Membership, sampled pairs and the
number of units used to assess uncertainty are discrete decisions.

The approximate 95% interval spans the supported parts of the common
rate profile from 0 to 80 cM/Mb. It can include gaps between two plausible
rates. An endpoint at 80 leaves higher rates unresolved. This interval
conditions on the selected markers, families and parental assignments.
It can be very wide in small families and can miss the population rate
when only some parents or families are informative. A zero estimate can
reflect too few observed changes to resolve a positive rate.

The precision flag checks whether the interval stays within a factor of
two of the estimate and clear of the upper search limit. When adoption
is enabled, Haploom uses the full profile, including the refined peak.
It gives equal prior weight to retaining the supplied rate and to a
continuous correction. The correction has a normal distribution on
the log scale centered at the supplied value, with one standard
deviation corresponding to a factor of two. The working rate is the
geometric mean under this combined model. It minimizes expected squared
error in the log rate. A configured zero and cases without supported
linkage keep the supplied value.

In the rate summary, `weight` is the fitted share of the continuous
component under these assumptions. It does not quantify the probability
that a supplied map is wrong. The interval describes the raw conditional
fit. Its precision flag is independent of the decision to apply the
working rate. One informative family can influence the rate even when
the population mean is uncertain. Above 80 cM/Mb the calculation uses
the evidence at 80, without resolving higher rates. Short crosses can
give only modest corrections, and an already correct fallback can move.
Keep the default `"veto"` when the supplied fallback should stay fixed.

Determined-site counts measure information relative to one resolved
homologue sign. A marker can contribute up to three such units. Contrast
shares summarize where genotype evidence comes from. They do not count
independent informative meioses. Unknown parents keep a consistent
ordering by source fraction. Distinct class alternatives, including an
equal-mean pair without a supported orientation, are projected locally.
The rate calculation approximates dependencies among those alternatives
along the chromosome. A family's weight is its influence in the common
rate fit. The additional error term models independent redraws and the
tract term models persistent errors, with correlation length 200,000 bp.

A joint fit has one compact progress file, `relatedness/search`, beside the
pilot. It records completed source estimates, the current partition after
each accepted sweep, the alternative search order when it first differs,
the support calculation and the working rate. Use `status` to inspect
`relatedness.phase` and `sweep`. A missing sweep number means a complete
phase was saved. The partial state cannot supply families to discovery.
Resume reloads the public likelihoods and rebuilds temporary messages.
It can repeat the interrupted sweep or rate calculation and the final
link report. A completed phase stays available. The finished family product
replaces the need for the temporary search file.

Repeat the command to reopen its checkpoint and repair missing or interrupted
tables. Omitting the outlier rate reuses the recorded value, whether
estimated or supplied. A supplied value must match it. For a different
pilot, start from a checked copy through quality. The checkpoint keeps
the selected axes and fitted summaries. Local source messages remain available only
during fitting. The standalone command does not infer the final pedigree
or the crossover map.

## Independent jobs and copies

```sh
bin/haploom init docs/examples/simulator.toml --output divided --cores 2
bin/haploom evidence divided --contigs x --cores 1
bin/haploom evidence divided --contigs y --cores 1
bin/haploom run divided --cores 2
bin/haploom copy divided --through evidence --contigs y --output subset
bin/haploom report subset --contigs y --output subset-tables --cores 1
bin/haploom run subset --cores 2
```

A managed run uses an empty `.haploom.lock` file in each directory it
claims for writing. Keep these files in place even after an interruption.
Ownership lasts only while the corresponding file lock is held. A lock
file can exist before any product is published. Shared storage must
coordinate advisory locks on the same regular file across all hosts.

Initialization is serialized and chooses the seed once. The two evidence
commands can run concurrently with separate grants. They publish only
their own complete ranges. A final `run` resumes missing work and gathers
in configured order. For a clean stop, `run --stop-after init` keeps the
input and `run --stop-after evidence` keeps observation products. A
copy through init preserves the complete input even if a later analysis
uses a subset. Copying through evidence also takes the selected durable
prefixes. The example copies the y checkpoint and reports only y. The last
command fills in x and reuses y. A new writer can continue the copy without
waiting for the original writer. The standalone report reads completed products without the
generating files. Give it a dedicated output directory. Repairing a missing
table keeps intact sibling files.

By default `copy` takes available products through assembly (or discovery when
assembly is absent), including committed prefixes on selected chromosomes. A
family fit, including a partial search, needs all configured observations
and assessments. The copy pins the last published search while a concurrent
writer can advance. Look for `family_search` in the copy receipt. A raw
transfer carries the saved revisions and warns about changed code. Continuing
under a changed revision still requires your explicit equivalence judgement.
The copy receipt distinguishes the requested names from these additional
dependencies. Use `--through` with `init`, `evidence`, `quality`,
`relatedness`, `discovery` or `assembly` to select a cut.
Derived tables are rebuilt when requested. For a native simulation the
copy also contains the private truth. Keep these archives private.

The standalone `report` command reads available complete products and
the saved settings. It can work after the original source files have
gone offline. Request one product with `--stage evidence`, `quality`,
`relatedness`, `discovery` or `assembly`. `output_selection.json` lists the active
contigs and the QC, discovery and assembly subdirectories. One writer owns
publication from start to finish.
A changed selection is withdrawn before replacement. If a write is
interrupted, rerun the same command before using its tables.
Follow the active list when changing selections. Previous
subdirectories can remain on disk. Use a separate destination for a
different experiment. Run-level family tables cover the full configured
axis even when a subset is requested for per-contig tables.

### Choose chromosomes

The **configured** list is the ordered input set. The **included** list
removes the persistent exclusions in `run.exclude_contigs`. The **active**
chromosomes are those requested for a particular product on this invocation.
With `init`, `evidence` or `run`, use `--exclude` to replace that exclusion
list and an empty `--exclude` to clear it. An omitted exclusion list
keeps the saved selection when resuming from either the run directory
or its original TOML. An explicit `exclude_contigs = []` clears it.
Keep at least one chromosome included.
An exclusion leaves the raw inputs intact. A saved automatic pilot fixes
the included list. To change it after that fit, make a new copy through
quality and set the exclusions there. Avoid changing exclusions while
another writer is active.

Use `--contigs` for the current invocation only. The effect depends on
the requested product.

| Product | Chromosomes used |
| --- | --- |
| Raw evidence | Any requested configured chromosomes. Standalone `evidence` requires an explicit list. |
| Quality stop | Included chromosomes, optionally restricted to a requested subset. |
| Relatedness | All configured chromosomes supply QC and family evidence. The automatic pilot and pooled library flags use only the included set. |
| Discovery | The same joint prerequisites as relatedness. By default fit the included set. An explicit list may name any configured chromosome, even an excluded one. |
| Assembly | The same joint prerequisites as discovery. The included set publishes under `<run>/assembly/`. A strict subset publishes under `<run>/results/<selection key>/assembly/`. Excluded chromosomes write isolated tables under `<run>/assembly/excluded/<sha256>/`. |
| Report | By default report available complete products on the included set. Use `--stage discovery --contigs NAME` or `--stage assembly --contigs NAME` to request saved products for an excluded chromosome. |

The first family fit needs every configured chromosome. After it commits,
an explicit discovery or assembly subset checks only its own observations
and QC plus the joint fit. The managed run record keeps the family key,
file stamp and scalar summary, including the working rate. A copy, changed
family file or interrupted publication requires a verified reopen. The pilot
and the family denominator still cover their original populations.
When all requested chromosomes are excluded there is no pooled observation
report. The per-chromosome receipts still identify the published outputs.

Use `report RUN --output TABLES` to gather completed shards and verify
their upstream records. The full assembly command also repairs combined
tables and fits missing chromosomes. A shard repairs its own report.
`status` marks a contig's tables current if the full publication or a
committed selection containing it is current. Always read the directory
in the receipt for the selection you want. A damaged sibling can block
a combined gather without blocking a healthy shard.

For example, use a fresh directory for this two-step analysis of
the small VCF.

```sh
bin/haploom run docs/examples/observed.toml --output divided-panels --exclude chr1 --stop-after discovery --cores 2 --memory-limit 2GiB
bin/haploom discovery divided-panels --contigs chr1 --cores 1 --memory-limit 2GiB
bin/haploom status divided-panels --json
```

Choose a block target under `[discovery]` in the original run TOML.
The default `target_cm = 0.25` and the narrower `target_cm = 0.1` use
[the same partitioning rules](haploom-discovery.md#choose-discovery-block-size).
The first call uses chr2 for the pilot and discovery. Family inference
includes chr2 and chr1. The second call fits chr1 with the same working
parameters. Both discovery entries are now complete, while `included`
still contains only chr2. To see which panels a `run` command produced,
read its `discovery` keys. Its `contigs` list includes the upstream work.

A copy selecting only excluded contigs restores the configured set at the
destination if it carries no family fit. Copies carrying the joint fit
preserve its selection.

Selections have separate report directories. Use `--lanes 1` to open a single
chromosome writer at a time while retaining useful parallel work inside it.
`--progress-minutes` controls the minimum interval between commits during
observation loading. The default is five minutes. Zero commits every block.
A chromosome's final batch is always committed.

A restart checks the original code and consumed data. If you have
independently established equivalence after editing a stage, you can pass
`--reuse-records` with the recorded stage names `init`, `evidence`,
`quality`, `relatedness`, `discovery` and `assembly` or select `all`.
Haploom retains the selected previous identities until `--reuse-records none`.
A requested choice is remembered only when the command succeeds.
It relies on your scientific judgement and cannot override changes to
input data or to the family pilot. A report's override applies only to
that invocation.
Use a separate run for a different experiment.

## Resource and failure behaviour

Automatic CPU selection uses affinity and the tightest visible ancestor
quota, rounding fractional CPUs up. An explicit CPU request must fit
affinity. External quotas can still throttle it. Memory accepts positive
byte counts or binary units such as `1.5GiB`. Choose a limit that covers the
runtime, shared data, preparation, result buffers, numerical libraries and
workers. Pass `--scratch PATH` to `init` or `run` to choose an existing writable
directory for temporary mapped buffers. With no override the simulator tries
`/dev/shm` and then the system temporary directory, normally set by
`TMPDIR`. A supplied path is binding. If no permitted volume can hold
the transfer, threads can compute the same draw without temporary files.
The controller compares reservations to live headroom and charges
potential spikes before dispatch. It credits growth in resident workspace
up to the active reservations, protecting the existing process footprint
and parked inputs. Nested helpers draw only from the unused part
of the caller's CPU limit. A running job can reserve space to extend
its own result while another caller queues for CPU. That reservation
must pass the same live memory limits. Returning a reservation or abandoning a failed
writer retires its credit. Pages that remain visible on the next
measurement cannot cover another caller's future allocations.
Mapped transfers claim scratch space before the first write. A concurrent
producer can use only the remaining space. The memory check includes
allocated scratch files even between mappings. It can count some mapped pages
twice while a worker is transferring data. If the volume fills after
admission, free space or change the scratch path before retrying. The
first run may need to compile native kernels. These commands prepare only named requirements and then check
their reuse under a narrower grant.

```sh
bin/haploom prepare variants variants-text map project --cores 2 > requirements.json
bin/haploom prepare --manifest requirements.json --cores 1
```

The manifest describes signatures and measured work. Code, compiler and
host target determine the local cache. No compiled artifact travels in
the manifest. A preparation with no names and no manifest selects all
current signatures.

For parallel import, the CSI provides estimates of how much work lies
between coordinates. Compressed size and indexed record counts determine
the reader request and where to cut. The decoded packet allowance matters
especially for files full of zeros. A reader continues through successive
packets on one open cursor. It accepts starts
only in its assigned range, even if a deletion crosses several ranges.
An interval may still require reading earlier compressed blocks. For P
readers and an inclusive positive 64-bit endpoint E there are at most
P × bit_length(E) queries per contig per staging attempt. Adjacent
ranges assigned to the same reader share a forward cursor and one
lookahead record. The reader counts an excluded record only in the
range that owns its start. A checkpoint still includes scanned
positions beyond the last retained site. On restart the
remaining ranges start after the last committed scan. One owner publishes
the packets in genomic order. When the memory grant allows, a parallel
reader buffers compressed packets on the same cursor up to one extra
decoded packet of space. The grant covers both endpoints and the
serialized copy. Smaller grants can continue one packet at a time.
Available file handles can limit the number
of readers and open writers even when CPU and memory are plentiful.

QC distributes independent chromosomes over processes when the work
repays startup. Short jobs use a shared thread pool. Both schedules
use the same analysis, output and recovery code. The node controller
in the calling process admits each worker, each observation tile and
each batch of libraries or read models. It shares the available slots
across the active chromosomes and widens new batches as chromosomes
finish. A single chromosome still distributes work over its markers,
libraries and model fits. Continuations and results retain their grants
through ordered reduction. A later worker error can interrupt a wait
for an earlier packet. Each admitted reader, calibration fit and family
task renews only its own deadline. A continuation cannot extend a
silent neighbour's lease. When a caller stops consuming work, running
siblings can stop between tiles. Their CPU and memory stay reserved
until the workers finish or a failed shutdown disables the grant.

QC counts supported overlap candidates before allocating their graph.
Only rows with candidates need a second sweep to populate it. A dense
group can still require quadratic memory, with 32 bytes per candidate
pair during fitting. Keeping those edges avoids repeating the measurement
test for every step of the weight solver. A mixed resume must leave room
for the largest saved or new assessment alongside optional interpreters.

The controller charges each process until it exits. When sizing
an optional team, it can wait for temporary work in another run
sharing this budget to finish. It excludes fixed inputs, memory
parked for reuse, the caller's own work and results whose release
depends on the caller. A smaller active team can keep working when
there is little memory for additional interpreters.

The controller deducts a parent's fixed data from the child limit. Before
holding a discovery plan it checks that a mandatory block can run. If
other plans occupy that space, it releases the provisional plan and
admits its reload with the measured block requirement. A newer checkpoint
can change the decoder size. The writer checks the size under its claim
and reschedules an enlarged input after releasing the previous worker
team. Finished chromosomes keep their results. Evaluation releases the
verified simulation manifest before scheduling its chromosome readers.

Discovery reserves space for its worker interpreters and a typical
active block per worker before admitting additional chromosome archives.
It prices the first wave using the actual widths of its blocks. It
initially reserves 32 live rows if the largest private block and a
worker would fit for each occupied slot. Otherwise it starts with
16 live rows. Both estimates allow the same space for retained
alternatives. These numbers only size memory. A request for more
rows widens the reservation and keeps the same scientific search.
The controller grants actual block, sample and chromosome workspace
from that same budget.

When worker processes are available, every active chromosome can run
one block. The number of additional blocks in progress across all
chromosomes cannot exceed the number of worker processes. This leaves
room for the workers to borrow CPUs for parallel sample calculations.
A finished sample wave returns surplus CPU slots together with their
workspace. An out-of-date loan cannot override the worker's return.
The same scheduling rule applies to the pilot, discovery, selection
and feedback. A block does not wait for a process to become available.

Under memory pressure only one chromosome may
be active while many of its blocks run in parallel. Storage for retained
candidates can grow independently of the live copying matrix. Feedback
and its saved progress preserve both capacities, including on restart. If a larger
panel needs more workspace, admissions pause and the previous team drains. Progress on each active
sibling renews its own deadline. Completed blocks can still commit.
A stall or an error interrupts the run.

One invocation has one grant. To share one grant across overlapping
operations within an interpreter use [NodeBudget](haploom.md#sharing-a-node-between-simulation-and-painting).
The scheduler controls cooperating callers in the same process. Assign
separate invocations non-overlapping grants at launch. A lock prevents
conflicting publication. It does not reserve another node's CPU or RAM.
The `run`, `init`, `evidence`, `quality`, `relatedness`, `discovery` and `assembly` commands record
events under `study/logs`. Inspection, independent reporting and copying
leave the source log untouched. The latest snapshot
separates sampled process use from claimed slots. Add `--profile` to
record periodic samples in the attempt log. A sudden process loss can
leave the last state recorded as running. Status reads headers and
committed ranges. Reading a product verifies its data.

The commands return 0 on completion or a requested stop, 2 for
invalid settings or an incompatible checkpoint, 3 for file access errors,
4 for memory failures, 5 for a timeout, 6 for a busy resource and
130 on a handled interruption. Unexpected
errors retain their traceback. Keep the original records before retrying.

## Python and Snakemake

```python
from haploom.api import run
from haploom.runs import status

result = run("docs/examples/simulator.toml", output="python-study", cores=2)
print(result["written"], status("python-study")["state"])
```

The API uses a fresh interpreter by default. Explicit `in_process=True`
checks preloaded numerical libraries and sets one numerical thread per
slot before import. A separately managed low-level caller can pass
`budget=` and a `progress(contig, sites, complete)` callback to
`haploom.runs.run`. Keep the main entry point guarded when starting
worker processes from Python.

The CLI and the in-process API use the same forkserver startup.
Compatible, ready native kernels can be loaded once for its children.
Loading a shared object does not replace the preparation check for
each requested task. Workers still use their assigned CPU affinity
and their grant’s memory accounting.

The [Snakemake example](examples/haploom.smk) reserves two CPUs and
2,048 MB (2,048,000,000 bytes) and reads its inputs relative to the supplied
checkout. Launch
where it can create a new `study` directory or set `run` as below.

```sh
snakemake -s docs/examples/haploom.smk --cores 2 --resources mem_mb=2048 --config checkout="$PWD" run=snake-study
```

The example initializes once and alternates configured chromosomes between
two evidence jobs. Each job receives a list in the original order. After
quality and relatedness finish, discovery and assembly use the same grouping
on the included chromosomes. Each stage reads the full run metadata a bounded
number of times. Starting one process per contig would read the full axis
once per contig. A single chromosome uses one job.

The example publishes tables with `report` and scores against
bound simulation truth with `evaluate` (when truth is present or supplied via
`--config truth=...`; disable with `--config evaluate=false`). By default,
`relatedness` estimates the blind genotype outlier probability automatically;
pass `outlier_rate` or `feedback_rounds` under `--config` on a fresh run to
override those settings. The workflow places checkpoints below
`snake-study/run`, command receipts in `snake-study/steps`, published tables in
`snake-study/tables`, and each evaluation in its own new directory below
`snake-study/scores`. Read `directory` in `snake-study/steps/evaluate.json`
to locate a completed evaluation. A forced repeat with `-R evaluate`
preserves existing scores, including when the repeat fails. Snakemake
owns the command receipts. Haploom owns the report files. An unchanged repeat
has no work. Use `-R report` with the same settings to repair missing tables
from the checkpoints.

The [discovery guide](haploom-discovery.md) and
[assembly guide](haploom-assembly.md) describe the per-chromosome receipts,
checkpoint recovery, and output tables produced by these stages; downstream
ancestry painting, final pedigree inference, and genotype exports remain open.
