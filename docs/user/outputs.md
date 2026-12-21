# Output dictionary

Published files are views of checked records. They contain released calls and
recorded diagnostics; missing alleles are never filled by general imputation.
All paths below are relative to the run's output directory. A partial run writes
only the products it has. Standalone export writes into the destination supplied
to `haplotypes export RUN DEST`.

[Exact report column tables](../reference/output-columns.md) are generated from
the writers' column constants and field descriptions. [Record schemas](../reference/records.md)
describe the typed products behind the files. This page defines the file-level
semantics and encodings that those tables cannot express.

## Coordinates, ordering and text

Positions are 1-based input SNP coordinates. Painting intervals labelled
`start, end` (`painting/sample_segments.csv`) are half-open `[start, end)`. The
inherited segments of `quality/segments.csv` are closed `[start, end]`: both
columns are positions of event cells, the first and the last of the segment.
Recombination call intervals use
`(left, right]`; reported uncertainty intervals have the additional meaning below.
A founder **row** is a panel haplotype; a VCF **row** is a genomic site.

Records use canonical sample-name order. Per-sample published tables and sample
VCF columns use the input sample order. Contigs follow configuration order.
Founder labels are local to an export segment. Export filenames percent-encode
contig names; every run-level table uses the original contig name in its leading `contig` column.
Rows concatenate contigs in configuration order, then retain each contig's existing order.
All table columns are snake_case; shared keys are `contig`, `sample`,
`component`, `founder`, `parent1` and `parent2`. VCF fields retain their standard spelling.
CSV uses standard quoting, including for JSON cells containing commas or quotes.

CSV files have no pandas index column. Ordinary floats use shortest round-trip
text; `NaN` and `None` become empty cells, and booleans become `True` or `False`.
Row-dictionary and painting writers encode list, tuple and dictionary cells as
JSON with sorted dictionary keys. Cohort-sized pedigree collections use counts
and ordered JSON values in `pedigree/cell_items.csv`; see [collection tables](#collection-tables).
Quality tables have their own fixed decimal formats and `NA` spelling, described below.

An integer column containing a missing floating value can contain `1.0`; an
integer-only column contains `1`. This is intentional column-wise text inference.
No rounding or integer cast is applied to make unresolved pedigree rows look like
resolved rows. Each output file is written through a neighbouring temporary file
and atomically placed; the export manifest is written last. Failed writes remove
their private temporary files and preserve any existing complete destination.

## D1: founder VCF

`export/CONTIG.founders.vcf.gz` (or `export/CONTIG.founders.bcf` from standalone
`haplotypes export RUN DEST --format bcf`) contains one haploid column per row of
each released segment, named `cC_Hk`. `C` is the segment's export index in genomic
order, and `k` is its released row index. These are not assembly component IDs.
`c0_H1` and `c1_H1` do not assert the same founder. Columns list segments in order,
then rows in ascending order. A cut or withheld segment uses the release's
content ordering; the file does not infer identity across a cut.

The default full-length site set includes every input biallelic SNP that reached
the site-quality filter, in increasing position. Loader-dropped multiallelic,
non-SNP and duplicate-position records are absent. A kept-site export includes
only retained sites. Fixed fields, in order, are `CHROM, POS, ID, REF, ALT, QUAL,
FILTER, INFO`, followed by `FORMAT, c0_H0, ...` when founder columns exist.
`ID`, `QUAL` and `INFO` are `.`; REF/ALT preserve input bases (simulations use A/C).
FORMAT is `GT`. A full-length kept site has `PASS`; a removed site lists its applied
removing rules in r1 through r5 order. A kept-site file uses `.` for FILTER.

Within a segment's first-to-last panel position, a panel allele is `0`, `1` or `.`.
Unknown calls, unsupported carrier alleles, assembly alternatives and refit
ambiguity stay `.`. At sites removed **only by r5**, a decided common allele can be
written to unblocked rows of the segment. It is the strict REF/ALT majority among
counted samples: usable AD totals first, fallback GT only when AD is unusable.
The GT fallback counts called alleles only. An exact tie remains unknown.
Rows identified by `r5_withheld_rows` stay missing.
Sites removed by r1–r4, unrepresented sites and positions outside a segment's span
stay `.`. A panel site absent from the kept axis is an error.

The r5 fill is an unreleased prior fill, not a call under the release error budget
(0.001): it is one cohort-wide allele with no founder-specific evidence, and its
records keep FILTER `r5`. Its error depends on what the r5 sites are. On known-truth
simulations, 0.04–0.25 % of filled cells were wrong where r5 sites are mostly
monomorphic among the founders (benchmark designs adq, d3p, f3c, famhsc), and 8–14 %
where they mostly carry founder-private alleles (TroMau-like designs and k16b: about
one wrong cell per site). When an error bound matters, use `PASS` records only, or
treat r5 cells as missing ([ou02](../methods/export.md#ou02)).

Header order is:

1. File format, htslib's PASS definition, source, contig, haploid GT definition.
2. For full-length files: r1–r5 FILTER definitions, `site_set`, `omitted_records`.
3. `founder_columns`, `founder_stage`.
4. Each `component` declaration, followed by deduplicated
   `##founder_count_verification`, `##founder_continuation_verification` and
   `##founder_ambiguity` declarations when present (emitted once per contiguous
   run of segments sharing a record within a single `SourceComponent`, with
   `ID=<prefix><idx>` for a single run or `ID=<prefix><idx>_<run>` when a
   record is split across non-contiguous runs or source components; giving
   `SourceComponent`/`SegmentIndex` when confined to one segment, or
   `SegmentStart`/`SegmentEnd` and `ComponentStart`/`ComponentEnd` when
   spanning consecutive segments of that source component).
5. `unobserved_founder_alleles` and its rule.
6. For full-length files: `common_allele` and `assembly_ambiguity_r5`.
7. For simulations: `synthetic_alleles`.
8. The tab-delimited column header.

A component declaration gives its ID, Start/End, founder and site counts,
withheld-carrier count, source component, segment index and ambiguity-withheld
count. Verification/ambiguity declarations give their uncertainty interval,
cause, domain or alternative count and evaluation status (including
`DomainSizeCapped=true` on `##founder_count_verification` when `DomainSize`
hit the `2^63 - 1` reporting ceiling); they do not supply
missing alleles. The header's exact descriptions are visible in the captured
[full founder header](../examples/full.founders.header.vcf.txt) and
[kept founder header](../examples/kept.founders.header.vcf.txt).

## D2: sample phase VCF

`export/CONTIG.samples.vcf.gz` (or `export/CONTIG.samples.bcf`) uses the same site
rows and fixed fields.
Columns are input sample names; FORMAT is `GT:PS`. A cell is `a|b:POSITION` inside
a released phase set, or `a/b:.` when unphased. Alleles are `0`, `1` or `.`;
partial calls such as `0|.:123` are possible, while wholly missing calls and removed
full-length sites are written `./.:.` without a phase set. There is no r5 common-allele fill in sample calls.
Unphased genotypes are written in ascending allele order, missing first (`0/1:.`, `./1:.`);
their order carries no phase.

A phase set starts at a component's first kept site and after each released
sample-specific phase break. PS is that start site's bp position, which need not
be heterozygous or itself phased. Sites outside a component are unphased. Displayed
frame-undetermined bit 2 makes a site unphased **without ending its set**: later
phased sites reuse its PS. Each set has an independent orientation; relative phase,
slot assignment and parental origin are different claims. Parent slots carry no
sex labels.

Header order is file format, htslib PASS, source, writer release, contig, GT, PS, then full-length
FILTER/site-set/omission lines, the simulation note when appropriate, one `##contamination` line for
each library whose likelihoods the run corrected for contamination, and columns.
A contamination line reads `##contamination=<ID=SAMPLE,Tier=...,Alpha=...,Donor=...,AlphaLowerBound=...>`.
`Tier` is `corrected` or `interpret_with_care`. `Alpha` is the share of foreign reads the correction
used, the `correction_alpha` column of `quality/contamination.csv`. `Donor` is the sequenced library
named as the source, or `.` when none is named. `AlphaLowerBound` is 0 or 1 as in that table. A run
that corrected no library writes no such line, so a file without them holds no corrected sample.
Observed [full sample](../examples/full.samples.header.vcf.txt) and
[kept sample](../examples/kept.samples.header.vcf.txt) headers are captured from real
produced files. Full and kept files each have one VCFv4.2 declaration and an
explicit `##haplotype_reconstruction_release=<version>` header naming the package
release that wrote the file (`haplotype_reconstruction.__version__`). htslib's inserted line is
`##FILTER=<ID=PASS,Description="All filters passed">`.

## VCF and BCF indexes

A VCF gets a tabix index (`CONTIG.founders.vcf.gz.tbi`, `CONTIG.samples.vcf.gz.tbi`)
when its **last written position** is below 2^29; otherwise it gets a CSI index
(`CONTIG.founders.vcf.gz.csi`). A BCF always gets `.csi`. The rule does not use the contig header length.
Data and index are created before placement; obsolete index types are removed.

## D3: export manifest

A run removes `export/manifest.json` before it replaces any exported file and writes it
again once every chromosome is current. If it is missing, the export is incomplete: run the
same command again to finish it.

`export/manifest.json` has schema `released-allele-export-v4`. Its ordered top-level
keys are `schema`, `release` (the package release that wrote the export),
`checkpoint_root`, `coordinate_system`, `unknown_allele`,
`founder_identity`, `unobserved_founder_alleles`, `sample_phase`, `synthetic_alleles`,
`reference_vcf`, `contigs`, `products`, `format`, `site_set`, `omitted_records`,
`founder_columns`, `founder_identity_flags`, `founder_continuity`; full-length
exports append `filters` and `common_allele`. `checkpoint_root` is the resolved
record location, and `reference_vcf` is the original display path or null, not a
requirement to re-open the source during standalone export.

Each contig entry lists `contig`, `files` in write order, `founder_components`,
`unobserved_founder_alleles` and the site summary. The site summary records written,
kept and removed counts, removal counts by applied rule, r5-only count, common
REF/ALT/tie and read/GT provenance counts, filter state, applied rules and loader
drops. Component entries retain the source component/row axes, segment index and
block span, zero-based `count_unverified_indices`, `continuation_unverified_indices`
and `ambiguity_indices` indexing the contig entry's deduplicated
`count_unverified_records`, `continuation_unverified_records` and
`ambiguity_records` tables (`count_unverified_records` entries carry
`combinations_capped` when recorded by the producer to mark `domain_size` values
capped at `2^63 - 1`), withheld counts, first/last
positions, marker/called/missing counts and founder stage. Inside
`continuation_unverified_records`, when an entry carries a non-empty
`overflow_release.local_groups`, repeated `source_anchor` and
`source_multiplicities` vectors are hoisted into
`overflow_release.source_anchors` and
`overflow_release.source_multiplicities_table`, and each compacted group entry
replaces those inline vectors with zero-based `source_anchor_index` and
`source_multiplicities_index` integers referencing those tables (readers expand
them back to inline tuples when decoding `FounderRelease`). Track selection adds
local column/file mappings; VCF selection adds VCF filename/column mappings.
Release diagnostics add identity-flag, continuity-break, ambiguous-allele and
verification counts, work counters and elapsed release time. A refit record adds
its ambiguous-allele count. Product selection determines which entries are present;
an omitted product is not represented by invented empty data.

## D4: founder identity flags

`export/founder_identity.csv` is header-only when no flag is present. Its
columns, in order, are `contig, column, component, founder, source_stage,
source_component, source_row, block, left_position, right_position, left_local_row,
right_local_row, left_partners, right_partners, at_release_break, reason, method,
status`.

Each row marks a change in a row's duplicate-partner set between adjacent atomic
blocks. The export segment owning the right block supplies `column`; source
indices identify the underlying row. Positions are the left block's last and right
block's first marker, in bp. Partner fields are comma-joined column names.
`at_release_break` is 0/1; reason is `local_duplicate_partner_change`, method is
`duplicate-partner-v1`, status is `diagnostic_only`. A flag is not a crossover call
or an instruction to merge columns.

## D5: founder tracks

Selecting `tracks` with standalone export writes `export/CONTIG.tracks.csv.gz`.
The gzip CSV header is `contig, component, pos, h0, h1, ...`. Rows list export
segments in order, then panel sites within each segment; they exclude full-length
filler sites. `component` is the export segment index and `hk` is row k local to
that segment. The header extends to the largest segment's founder count; cells
beyond a shorter segment's row count are empty, while an existing unknown allele
is `.`. Called alleles are `0` or `1`. Manifest `local_columns` retains its `Hk`
keys for the segment-local founder labels, which correspond to track columns `hk`.
The ordinary run selects founder and sample VCFs; standalone selection controls tracks.

## D6: report tables

The generated [column dictionary](../reference/output-columns.md) lists every
base column, position, meaning and unit, including the pedigree tables.

| Files | rows and ordering |
|---|---|
| `quality/samples.csv`, `quality/segments.csv` | Samples in input order; inherited-segment rows in recorded order; written only where sample QC ran |
| `painting/founder_support.csv`, `founder_support_windows.csv` | component, founder row, then window in genomic order |
| `painting/assembly_search.csv`, `founder_counts.csv`, `assembly_search_shadow_alternatives.csv` | Recorded final assembly join searches; components in order |
| `painting/sample_switches.csv` | Input sample order |
| `painting/sample_segments.csv` | Input sample, component, track, maximal run of one status/label/member set |
| `painting/label_continuity.csv`, `painting_model.csv` | Accepted relabellings in recorded order; model rows by component, including the contig genotype-outlier estimate |
| `painting/pair_sharing.csv`, `pair_sharing_chromosomes.csv` | Written only with `[painting] pair_sharing`; sample pairs in input order (the first sample is the earlier one); the chromosome table repeats the pairs for each contig in configuration order |
| `relatedness/families.csv` | Input sample order; each member repeats its family's parent slots and support |
| `relatedness/half_sib_links.csv` | Recorded sorted family-pair order |
| `pedigree/*.csv` | Stable input order where a `sample` column exists; otherwise recorded order |
| `founder_refit/summary.csv`, `family_phase/summary.csv` | One recorded summary per contig |
| `founder_refit/site_miss.csv`, `site_miss_fit.csv` | The sites with an allele-loss rate (the lost allele, ALT or REF, and the rate), contigs in configuration order and positions ascending; one row with the run's site-class mixture ([methods fr09](../methods/refit.md#fr09)) |
| `recombination/map.csv`, `recombination/crossovers.csv`, `recombination/meioses.csv`, `recombination/coverage.csv`, `recombination/junctions.csv`, `recombination/junction_members.csv`, `recombination/summary.csv` | bins, edges, calls or loci in recorded order; genome-wide tables concatenate contigs in configuration order |
| `ties/decisions.csv` | Contigs, stage order, record-group string, kind string; run-level pedigree last |
| `simulation/truth_pedigree.csv` | Analysed samples in pedigree order; parent names may identify unsequenced individuals |

Relatedness parent slots and their support describe the family model. A slot sample is a sequenced sample whose genotypes serve the family model as a parent's would. It may be a parent, a child (for a one-member family the two directions tie), a sib or another close relative. Parent calls, direction and their support belong to the pedigree stage.

### Quality and painting details

Quality missing/non-finite numbers are `NA`; absent partners are `-`. The sample
formats are: eligible windows one decimal, LRT two, foreign fraction four, foreign
and artefact shares five, artefact peak four, heterozygote fit three, dispersion
four, error fit six. Segment events have one decimal and minor-read fractions
three. `flagged` is 0/1.

Painting support counts each sample once per called founder allele if released
named ancestry and positive read depth both support it. Pooled candidates are
counted separately, never as named carriers. Summary means/minima use called
alleles; without calls they are empty. These tables read the painted panel, while
export withholding can use the refit panel. They are diagnostics of correlated
samples, not independent lineage evidence. Support windows use
`outputs.reports.painting.WINDOW_SITES` panel sites.

The painting tables, the pair sharing and the founder export's carrier rule read the published calls: the
painting's release rule at the shared release posterior 1 - `RELEASE_ERROR`
([release](../methods/release.md#rel01)). The contamination screen, the pedigree and the family phase read the
same rule at the painting's evidence level `minimum_release_posterior` (0.9), which is not a user-facing call; the
founder refit reads the decoded pairs with their posterior masses.

Painting segment status is one of `INELIGIBLE_NO_EVIDENCE`,
`LOW_POSTERIOR_ABSTENTION`, `SINGLETON_NAMED`, `POOLED_EQUIVALENCE`, `BACKGROUND`,
`UNANCHORED_TRAJECTORY`, `LOCAL_ALLELE_EQUIVALENCE`, `SWITCH_INTERVAL`. `label` is
populated only for a singleton named run; `rows` joins row indices with semicolons.
Pair sharing ([PR20](../methods/painting.md#pr20)) counts the founder rows two samples' tracks share in bins
where all four tracks are `SINGLETON_NAMED`. `ibd0`, `ibd1` and `ibd2` are shares of that jointly named
length (`named_morgans`, working-map Morgans) and are empty when it is zero. `coverage`, `candidates`,
`unidentified` and `abstained` split the painted length by the pair's worst track (named; candidate rows;
background or unanchored; abstention) and sum to 1. The shares are relative to the panel's founder rows:
founders that assembly could not separate count as one row.

Switch ratios use the median over samples painted in at least one component,
without generation groups; a nonpositive median gives an empty ratio.
In `painting/painting_model.csv`, `reset_rate_per_morgan` is the estimated rate r at
which a track redraws its label, per Morgan. A redraw can return the same label, so a
track on a label with destination probability p changes label at the lower rate
r (1 - p) per Morgan; with six equally likely labels that is 5/6 of r. The reset rate
is not a crossover rate. `error_share` is the share of anchored track length inside
panel-error runs, and `error_run_mean_bp` is the mean length in bp of a run that keeps
its label, 1 / ((1 - `error_share`) x the chain's rate per bp); it is empty when the
component has no error state. For example a share of 0.01 and a rate of 0.0001 per bp
give 1 / (0.99 x 0.0001) = 10,101 bp. `emission_divisor` and `path_divisor` are the
confidence and path divisors per full reference window: the first sets the strength of
the release posteriors, the second the strength at which the labels were decoded.
`continuity_budget_reached` is true when label continuity stopped at its check budget
in some iteration, so lower-ranked candidates were not checked.
Assembly-search rows describe each recorded final-assembly join search: its event
records in order, then one closing record. Every row starts with `level`,
`first_variant_1based`, `last_variant_1based` (the joined batch's level and its first
and last variant, 1-based) and `assembly_search_row` (the row's zero-based ordinal
within the contig, the key of the [collection tables](#collection-tables)). Columns are the first-seen union of the records' fields,
so a field absent from a record is blank. An event record has a `stage` field naming
its kind (`beam_covering_proposals`, `linker_em`, `join_replay`, `parent_shadow_join`,
`count_death`, `count_birth`, `count_seed`, `count_revisit`, `count_backstop`,
`count_shadow_ambiguity`, `pool_saturation`, `symmetric_tie`, `terminal_choice`,
`terminal_cycle_covered`) and carries that event's recorded operands. The closing
record holds `total_full_scores`, `final_panel_size`, `final_likelihood` (join log
likelihood, nats), `initialization` (the anchor panels scored at the start),
`selected_initial_anchor`, `sweeps`, `tier1_sweeps`, `sweep_backstop`,
`tier2_passes`, `tier2_accepted`, `saturation_steps`, `saturation_accepted`, `quota`,
`ladder_top`, `ladder_extended`, `quota_backstop`, `count` (the
count step's tallies), `count_exact_scores`, `count_exact_sample_scores`,
`pool_sizes` (original, final, largest), `certified`, `backstop_reached`,
`pool_backstop`, `tie_events`, `work_counters`. `sweeps` counts
tier-1 sweeps plus accepted tier-2 moves; `certified` means that no move improves
the panel and the count rule is quiescent at every rung. Births that duplicate a
selected founder are tried only at steps with a confirmed trap: in `count`,
`trap_indicators` is the most paths without sequence of their own that one step
nominated on a score bound, and `traps_confirmed` counts the steps where one of
them passed on its exact score. `backstop_reached` and
`pool_backstop` mean that the search stopped at a backstop and is not certified.
The search and count rules are described from [AJ14](../methods/assembly.md#aj14)
to [AJ25](../methods/assembly.md#aj25). List and dictionary values are JSON. Work counters are diagnostics; measured whole-join
and component durations remain in assembly records, and task durations in run records.
Feedback searches belong to selection's context assemblies.

Checkpoint layout markers carry the checkpoint-layout compatibility floor (`4.15`),
while invocation records, export manifests and VCF/BCF headers record the writer's
package release (`haplotype_reconstruction.__version__`). Readers accept compatible
outputs from `4.15` through the installed release on major line `4` and refuse
incompatible checkpoints and exports; re-run their original inputs with the installed
release in a new output root. The published format-1 kernel manifest and standalone
payload-file codecs remain available.

Each report family also leaves a receipt, `.report_receipts/FAMILY.json`, holding the identities of the
records it was written from and the files it wrote. A later run (the finishing `haplotypes run` of a scattered
workflow, or a resume) reuses the family's files while its receipt still matches instead of rewriting them.
Deleting the directory only makes the next run rewrite the reports.

Task resource detail is retained in `run_records/*.tasks.jsonl`, including after
success or failure. The matching invocation JSON holds `task_count` and
`task_summaries`, one aggregate per stage: task outcomes, summed measured task
wall and CPU seconds, `publish_lock_wait_seconds`, `publish_fsync_seconds`,
maximum measured task peak bytes, maximum starting and peak thread counts, and
known task failures. Publish wait includes the process append lock, cross-process
file lock and grouped durability barrier. Fsync seconds measure calls made by the
task, including container creation; a task covered by another publisher's fsync
records the barrier wait instead. Each task row carries both publish fields;
failed tasks retain measured publish times when their exception reaches the
coordinator, or null when the worker dies without reporting them. Missing measurements for failed
tasks are not estimated. Nested stage timers retain inclusive and exclusive
wall time separately; summed task wall time can exceed invocation wall time.
Invocation JSON records record the writer's package release
(`haplotype_reconstruction.__version__`) and use the `run-record-v5` schema; readers
accept compatible `run-record-v5` records from `4.15` through the installed release.
Readers use the retained task log for detail and the bounded aggregates for status.
Incompatible invocation formats are refused.

### Collection tables

`painting/assembly_search_shadow_alternatives.csv` contains one row per shadow
alternative. The parent key is `contig, assembly_search_row`; the latter is a
zero-based ordinal across all search events and closing records within a contig.
Level and span can repeat and are not a unique key. `alternative` is the
zero-based list position; `value` is the original alternative dictionary as
sorted-key JSON, preserving nulls and absent keys. The parent's
`shadow_alternatives` cell is the number of alternatives: zero for an empty list,
empty when the field is absent. Group on the parent key, order by `alternative`
and JSON-decode `value` to recover the recorded list exactly.

`painting/assembly_search_items.csv` separates symmetric and plateau families:
`panels`, `alternatives`, `observed_panels`, `replay_panels`,
`cycle_excluded_panels`, `values`, `minimum_switches` and `source_passes`.
Each parent list becomes the bounded JSON descriptor `{"items": COUNT}`.
Scalar census values in the same column remain scalar. Child rows carry
`contig, assembly_search_row, column, item, value`; `value` is a JSON element.
Order items by index and JSON-decode them to reconstruct each list, including
empty lists. The replay budget bounds executed continuations, not all recorded
alternatives, which is why these lists also use child rows.

`pedigree/cell_items.csv` separates the following cohort-sized collections. Its
key is `source_table, sample, column, item`. Parent/child keys are empty. `source_table` omits `.csv`, `column` is snake_case,
`item` is zero-based and `value` is JSON. Parent cells give item counts. Empty
collections have count zero and no item rows. Items retain record order; they
are grouped by table and column, then parent-row input order.

| Parent table | Collection columns | Decoded item |
|---|---|---|
| `candidate_sets` | `parent1_candidates`, `parent2_candidates` | Sample name |
| `candidate_sets` | `configuration_candidates` | List of zero, one or two parent names |

To reconstruct tuple text for a candidate cell, form a tuple of
decoded items and use Python `repr`; configuration items become inner tuples.
Brace-set cells join decoded names with commas inside braces. Support,
and evidence-configuration cells join decoded items with
semicolons. This recovers their complete former cell text, including item order
and formatting, without parsing delimiters inside sample identifiers.

`recombination/junction_members.csv` has `contig, locus, column, item, value`.
`column` is `parents` or `children`. The ordered values preserve individual identifiers, including literal semicolons. The corresponding cells in `junctions.csv` contain item
counts. Repeated child names remain repeated.

`founder_refit/excluded_samples.csv` contains `contig, item, sample`: one row
per excluded sample, with a zero-based item index in recorded order. Its parent
is the contig row in `founder_refit/summary.csv`, where `excluded_samples` is a
count. Group child rows by contig and order by item to recover the complete
original JSON list. An empty list has count zero and no child rows.

Other collection cells have explicit producer bounds: assembly joins use at
most `AssemblyParameters.batch_size` input components (default 10); nearest
shadow arrays use `CountRuleParameters.shadow_combinations` evaluations (default
2048); refit histories use `100 + 20 K` sweeps and count decisions use the
incoming-count domain up to twice K. Join replay work arrays use at most four executions; refinement continuations
use 16 leaves. Their unbudgeted source families use child rows.
Painting candidate rows and export partner sets use at most K founder labels.
Proposal, census, timer and work-counter dictionaries have fixed key vocabularies;
leading evaluated alternatives contain at most two entries. These are bounds on
collection cardinality, not a universal character limit for arbitrary sample
names or custom parameter values. JSON summary documents may grow in rows or
keys; they are documents rather than table cells.

### Relatedness JSON

The stage publishes families, their parent slots and half-sib links; it reports no pairwise
identity-by-descent shares ([why](../methods/relatedness.md#pairwise-identity-by-descent)). Family IDs are canonical dense
ranks ordered by the family's smallest canonical member index. They are not that minimum index itself. Empty parent-slot cells denote latent
slots. `relatedness/summary.json` contains exactly these keys, in order.

| Key | Meaning |
|---|---|
| `families` | Number of fitted full-sib families |
| `sequenced_parent_slots` | parent slots filled by a sequenced sample |
| `half_sib_links` | released half-sib links between families |
| `loglik` | The composite family model's final log-likelihood, nats |
| `sweeps` | Move sweeps of the family search |
| `converged` | Whether the family search converged within its sweep limit |
| `search` | Which of the two bounded searches supplied the released partition |
| `search_margin` | That search's objective minus the other search's, nats; null when the other search was not measured |
| `family_sites` | sites on the family evidence axis |
| `chromosome_sites` | Object: family sites per contig, in configuration order |
| `recombination_rate` | Object: the genome-wide recombination rate estimated from the families and the working-map decision ([rl20](../methods/relatedness.md#rl20)), keys below |

`recombination_rate` has these keys, in order. Rates are cM/Mb; a value that does not exist is null.

| Key | Meaning |
|---|---|
| `estimate_cm_per_mb` | One genome-wide rate from the used families' pairs; null without an informative family |
| `interval_cm_per_mb` | 95 % percentile-bootstrap interval `[low, high]` of the kind below |
| `interval_kind` | `family_unit` (two-level bootstrap: families, then their equal-material units; five or more 1-Morgan units of material), `family` (else five or more families) or `none` |
| `meioses` | Meioses of the used families (two per member) |
| `determined_sites_per_pair` | Meiosis-weighted mean of the used families' median selected sites per pair |
| `families_used` | Informative families the estimate uses; `rate_estimate = "adopt"` adopts only with at least five |
| `error_rate` | The fitted isolated genotype-error mixture |
| `artefact_rate_per_mb`, `artefact_length_kb` | The fitted artefact-stretch nuisance |
| `at_grid_edge` | Whether the estimate lies at an edge of the rate grid |
| `gate_passed`, `gate_reason` | The adoption gate and why it passed or failed |
| `supplied_rate_cm_per_mb` | `[genetic_map] rate_cm_per_mb` |
| `rate_estimate` | The `[genetic_map]` mode the decision read (`veto`, `ignore` or `adopt`) |
| `decision` | `adopted` (the working map's fallback rate, for contigs without a map file and beyond map files' knots, is the working rate; only with `adopt`) or `kept` (the supplied map is the working map) |
| `decision_reason` | Why |
| `working_rate_cm_per_mb` | The fallback rate used by every later stage |
| `contigs_using_working_rate` | Contigs whose map changed (every contig's fallback stretches; empty unless adopted) |
| `warning` | The warning printed once in the run log; null when none |
| `families` | Array, one object per family of two or more members: `family`, `members`, `model` (`two_indicator` with a sequenced slot, `xor` with two latent slots), `pairs`, `determined_sites_per_pair`, `estimate_cm_per_mb`, `status` (`used`, `inconsistent`, `no_informative_sites`, `too_little_information`), `inconsistency_nats` (dropped families) |
| `per_chromosome_cm_per_mb_diagnostic` | Object: the rate per contig at the shared nuisance; a diagnostic only, never a map |

### Pedigree tables and JSON

The estimate concerns parents present among the analysed samples. A zero means neither is present.
A withheld row leaves presence open. Only a complete singleton asserts that the second parent is absent.

| `assertion` in `pedigree/budget_assessment.csv` | Named parents | Observed count bounds | Exact configuration |
|---|---:|---|---|
| `pair` | 2 | 2 to 2 | yes |
| `zero` | 0 | 0 to 0 | yes |
| `single` | 1 | 1 to 1 | yes |
| `partial` | 1 | 1 to 2 | no |
| `second_set` | 1 anchor | 2 to 2 | no |
| `unresolved` | 0 | 0 to 2 | no |

`estimated_error` is the model allowance for the selected statement. An unresolved row has an empty
estimate. The pair, zero, single and partial risk columns describe individual proposals under the fitted
model, with one as the value for an unavailable proposal. The candidate risks do not sum to one. Passing `release_error_budget` is necessary
for release. Competing relationships and directed graph conflicts can also cause withholding. If a named
claim loses support, a singleton or zero that depended on the direction of that edge may be withdrawn
even if its own candidate risk looks small. These estimates depend on the training and calibration simulations.

`pedigree/relationships.csv` and `pedigree/complete_relationships.csv` contain exact answers.
`pedigree/partial_relationships.csv` contains the named edges used for family phase and the bounds
`observed_parent_count_minimum` and `observed_parent_count_maximum`. In particular a partial row
keeps its name here while the exact tables remain unresolved. Parent order is canonical and carries
no sex interpretation. `pedigree/candidate_sets.csv` lists the released configuration if resolved.
A resolved zero has one empty configuration. A withheld row has no configuration entry.

If a parent and child are supported but the direction conflicts with chromosome
continuity, see `pedigree/undirected_pairs.csv`. A row with `relationship` equal to
`parent_child` and `direction` equal to `unresolved` identifies the two samples
in input order. Either could be the parent. A per-sample status of
`parent_child_direction_unresolved` points to this table. The relationship
adds no named parent, no count and no phase or recombination edge. A separate
supported relationship for either sample can still appear in its own row.
An empty table has the header only.

For example, suppose a child has the supported parent A and the second parent is either B or C.
The partial table shows A in `parent1`, a blank `parent2`, and count bounds of two and two.
The complete table remains unresolved. The count view states two observed parents. The candidate
table has two second-parent members and two configurations, (A, B) and (A, C). The actual names and
pairings appear in the [collection tables](#collection-tables).

`pedigree/second_parent_sets.csv` provides direct membership rows. The example produces one row with
`anchor` A and `candidate` B, then a second with `anchor` A and `candidate` C. The
`sample`, `set_size` and `set_risk` values repeat. The order within a child follows the canonical
sample order and carries no rank. Read the risk once for the joint assertion. It does not measure the
chance that B is the parent. Only A reaches phase. A child without a released set has no membership rows,
zero set size and blank set risk in the assessment table. For a set row, `estimated_error` contains
the joint estimate. The assessment table retains `partial_risk` for the anchor alone.

`pedigree/summary.json` records `regime` as `budget` and explains the fitted target in `release`.
`informative_contigs`, `omitted` and `eligibility` describe the data and candidate universe. The
working length and nominal units in `reach` are descriptive (`assessable_morgans` and
`standard_morgans` are `null`, as the budgeted decision uses no length-cut thresholds). All calls
come from the one [budgeted decision](../methods/pedigree.md#pd18). Separate resampling, guard-vote,
junction and configuration-fit summaries are not written. An empty table does not imply a
measured value of zero.

Pedigree rejects `N < 3` analysed samples (`InputError`). At `N = 3` (`n < 4`, or when zero
informative contigs or bins exist), the budgeted predictor abstains on every sample: `reach.assessable`
is `false`, every row of `pedigree/budget_assessment.csv` has `assertion` set to `unresolved`, a
blank `estimated_error` and candidate risks of `1`, no edges or second-parent sets are issued, and
`pedigree/search_diagnostics.csv` records zero `m2_panel_parents` and zero `scored_m2_pairs` (with
`m2_panel_capped` set to `False`).

The per-row `regime` suffix identifies the budgeted release. `pedigree/parent_state_calls.csv` flags
resolved counts, including second-parent sets. The local winner and displacement diagnostics of a configuration fit are inapplicable.
`pedigree/search_diagnostics.csv` counts eligible donors, admitted donors with overlapping evidence and pairs with joint observations actually scored for ranking. `m2_panel_capped` is true when more than 128 donors overlap the target. A tied cutoff can leave the admitted panel smaller than 128. Omitted counts include silent donors.
`pedigree/chromosome_summary.csv` describes the contributing components and markers.

### Recombination and ties

Map CSVs give bp bin bounds, expected/called crossovers and exposure, rates in
cM/Mb, effective meioses and cumulative observed cM at the right edge. `recombination/coverage.csv` lists spans between consecutive released markers of
a followed stretch. The chain-centre coordinates in coverage and crossover rows retain fractional bp. The reported outer uncertainty bounds are integer bp. These same callable spans define map coverage, called exposure,
junction decidability and evaluation; an unresolved or interrupted stretch contributes no span. A called
crossover lies between centres of consecutive released chain bins; its reported
uncertainty interval includes both bins' bp bounds. Evaluation reads a true event
in `(low, high]`, and its boundary rule is stated explicitly in the metrics.
The joint endpoint lower bound is `max(0, left_probability + right_probability - 1)`.
`recombination/junctions.csv` uses the `JunctionLocus` fields in order. `pairing_search` distinguishes full comparison, a capped panel, omission by the cap and inactive loci. A zero score for an omitted locus supplies no evidence about a pairing. `pairing_tests` counts all possible locus pairs for the conservative multiplicity correction.
`recombination/maps.pdf` has one 9 × 6 inch page per contig in configuration
order, plotting expected and called rates against Mb and an effective-meiosis staircase.

Units of `recombination/map.csv`: both rates are crossovers per meiosis and base, scaled to
cM/Mb, so one expected crossover in 1,000,000 followed meiosis-bp is 100 cM/Mb.
`c_m_on_covered_bp` is a genetic length in cM, `rate_c_m_per_mb` x `covered_bp` / 1,000,000,
and the cumulative column adds it up along the contig. In `recombination/summary.csv`,
`crossovers` is the number of called crossovers (the contig's rows of
`recombination/crossovers.csv`) and `expected_crossovers` is the sum of the map's expected counts.

`rate_c_m_per_mb` is conditional on the working map; it is not an independent estimate of it.
Between two released markers the data give only whether the number of crossovers is odd or
even. The expected number given that parity is computed from the working map's genetic length
of the interval: the supplied map, or `[genetic_map] rate_cm_per_mb` where there is none.
Where released markers are close together the working map hardly matters. Across long
unreleased stretches the reported rate moves towards the working map's own rate. Under the
Poisson model the method uses, with a true rate of 2 cM/Mb and a working rate of 5 cM/Mb, the
expected reported rate is 2.05 cM/Mb when consecutive released markers are 250 kb apart and
2.96 cM/Mb when they are 5 Mb apart. `called_rate_c_m_per_mb` counts called crossovers only, so
the working map does not set its level (the map only divides a call among the bins its
interval spans). It misses every even number of crossovers between two markers: its expected
value is 1.99 and 1.81 cM/Mb in the same two cases. Read the two rates together, with `unresolved_chain_bins`
of `recombination/meioses.csv`, before interpreting a difference in rate between regions.

`ties/summary.json` has these keys, in order:

| Key | Meaning |
|---|---|
| `conventions` | The documentation path of the [tie rules](../methods/ties.md) |
| `reverse_conventions` | Whether the run used the mirrored arbitrary conventions |
| `contigs` | Contigs counted, in configuration order |
| `stages` | Per stage: `tie_classes` (`decisions`, `inside_tie`, `wide`, `boundary`, summed over class kinds) and `bands` (`comparisons`, `inside_band`, summed over threshold-band kinds) |
| `kinds` | Per stage and kind: the four counts of `ties/decisions.csv`, summed over contigs and record groups |
| `ambiguity` | Recorded ambiguity flags: discovery blocks whose selection was taken inside a tie (`ambiguous`, `tied_alternatives`) and the margin of each block's founder-count choice (`score_margin`); final founder-count calls marked ambiguous; refinement count decisions whose tied refits disagree |
Counters come only from the declared evidence, discovery, selection, assembly,
painting and pedigree sources, without duplicate final-assembly or context-refit
counters. Band kinds are summarised separately. Finite discovery score margins use
the **upper middle** element as median: margins 0.2 and 0.8 yield 0.8. This differs
from the arithmetic median used by other reports. Timing columns and work counts
are diagnostics, not evidence or release probabilities.

### Empty tables

The run-level quality, painting and recombination tables retain their headers
when empty. A contig with no rows contributes no rows; a contig where sample QC
did not run contributes no quality table part. Optional unavailable products
remain absent. Refit/phase summaries constructed without rows remain a single
newline with no header. Pedigree emptiness follows each view: an empty
relationship, candidate-set, search-diagnostics or chromosome-summary table is
headerless, while the other pedigree tables retain their columns (an empty
`pedigree/second_parent_sets.csv` is its header line). An empty available table
does not imply a zero-valued scientific estimate.

<!-- output-columns:start -->
### Complete report column inventory

Columns below are in publication order and agree with the generated
[column dictionary](../reference/output-columns.md), which adds each column's meaning and
unit. Conditional pedigree columns and dynamic assembly-search columns follow the rules
immediately below the table; evaluation, tracks and identity columns are listed in their
own sections.

| Table | Columns |
|---|---|
| `quality/samples.csv` | `contig`, `sample`, `observed_cells`, `eligible_cells`, `eligible_windows`, `minor_cells`, `near_private_cells`, `lrt`, `foreign_fraction`, `foreign_fraction_at_ceiling`, `detection_floor`, `detection_limit_same_population`, `detection_limit_same_population_capped`, `detection_limit_divergent`, `detection_limit_divergent_capped`, `c_pop`, `foreign_share`, `artefact_share`, `artefact_peak`, `heterozygote_fit`, `heterozygote_dispersion`, `error_fit`, `flagged` |
| `quality/segments.csv` | `contig`, `sample`, `partner`, `start`, `end`, `events`, `cells`, `minor_read_fraction`, `partner_minor_read_fraction` |
| `quality/flagged_libraries.csv` | `sample`, `contigs_flagged`, `contigs_assessed`, `max_foreign_fraction`, `at_ceiling` |
| `quality/contamination.csv` | `sample`, `alpha`, `own_error`, `alpha_lower_bound`, `z`, `corrected`, `donor`, `correction_alpha`, `donor_residual`, `tier` |
| `painting/sample_segments.csv` | `contig`, `sample`, `component`, `track`, `start`, `end`, `status`, `label`, `rows` |
| `painting/label_continuity.csv` | `contig`, `component`, `atomic_span`, `position`, `row_a`, `row_b`, `score_gain_switches`, `painted_switch_change`, `winners`, `losers`, `winners_ato_b`, `winners_bto_a`, `identity` |
| `painting/painting_model.csv` | `contig`, `component`, `first_variant_1based`, `last_variant_1based`, `bins`, `states`, `error_capable_classes`, `reset_rate_per_morgan`, `error_share`, `error_run_mean_bp`, `site_correlation`, `robustness_epsilon`, `emission_divisor`, `path_divisor`, `eligible_samples`, `continuity_budget_reached` |
| `painting/founder_support.csv` | `contig`, `component`, `founder`, `first_variant_1based`, `last_variant_1based`, `break_before`, `break_after`, `marker_count`, `called_alleles`, `missing_alleles`, `observed_carrier_samples`, `called_sites_without_observed_named_carrier`, `minimum_observed_carriers`, `mean_observed_carriers`, `observed_pooled_candidate_samples`, `mean_observed_pooled_candidates`, `called_sites_without_observed_named_or_pooled_candidate`, `support_basis` |
| `painting/founder_support_windows.csv` | `contig`, `component`, `founder`, `first_variant_1based`, `last_variant_1based`, `marker_count`, `called_alleles`, `missing_alleles`, `called_sites_without_observed_named_carrier`, `mean_observed_carriers`, `mean_observed_pooled_candidates`, `called_sites_without_observed_named_or_pooled_candidate` |
| `painting/assembly_search.csv (prefix)` | `contig`, `level`, `first_variant_1based`, `last_variant_1based`, `assembly_search_row` |
| `painting/assembly_search_items.csv` | `contig`, `assembly_search_row`, `column`, `item`, `value` |
| `painting/assembly_search_shadow_alternatives.csv` | `contig`, `assembly_search_row`, `level`, `first_variant_1based`, `last_variant_1based`, `alternative`, `value` |
| `painting/founder_counts.csv` | `contig`, `component`, `first_variant_1based`, `last_variant_1based`, `founder_rows`, `founder_count_ambiguous`, `undecided_count_cycles`, `count_step_founders_before`, `count_step_ambiguous_decisions`, `count_step_decisions`, `join_count_cycles`, `join_undecided_cycles`, `join_ambiguous_count_calls`, `feedback_join_count_cycles`, `feedback_join_undecided_cycles`, `feedback_join_ambiguous_count_calls` |
| `painting/sample_switches.csv` | `contig`, `sample_index`, `sample`, `painted_components`, `painted_switches`, `cohort_median_switches`, `switches_over_cohort_median`, `contamination_tier` |
| `painting/calibration_divisor.csv` | `contig`, `divisor`, `fold`, `log_predictive_density`, `path_score`, `cells`, `selected`, `selected_path` |
| `painting/pair_sharing.csv` | `sample_a`, `sample_b`, `ibd0`, `ibd1`, `ibd2`, `named_morgans`, `coverage`, `candidates`, `unidentified`, `abstained` |
| `painting/pair_sharing_chromosomes.csv` | `contig`, `sample_a`, `sample_b`, `ibd0`, `ibd1`, `ibd2`, `named_morgans`, `coverage`, `candidates`, `unidentified`, `abstained` |
| `pedigree/budget_assessment.csv` | `sample`, `assertion`, `release_error_budget`, `estimated_error`, `pair_risk`, `zero_risk`, `single_risk`, `partial_risk`, `set_size`, `set_risk` |
| `pedigree/undirected_pairs.csv` | `sample_a`, `sample_b`, `relationship`, `direction` |
| `pedigree/second_parent_sets.csv` | `sample`, `anchor`, `candidate`, `set_size`, `set_risk` |
| `pedigree/relationships.csv` | `sample`, `parent1`, `parent2`, `parent_state`, `observed_parent_count`, `inference_status`, `release_evidence`, `relationship_basis`, `contamination_tier` |
| `pedigree/partial_relationships.csv` | `sample`, `parent1`, `parent2`, `parent_state`, `observed_parent_count`, `inference_status`, `parent1_supported`, `parent2_supported`, `exact_configuration_resolved`, `observed_parent_count_minimum`, `observed_parent_count_maximum`, `release_evidence`, `relationship_basis`, `contamination_tier` |
| `pedigree/complete_relationships.csv` | `sample`, `parent1`, `parent2`, `parent_state`, `observed_parent_count`, `inference_status`, `contamination_tier` |
| `pedigree/candidate_sets.csv` | `sample`, `parent_state`, `observed_parent_count`, `parent1`, `parent2`, `parent1_candidates`, `parent2_candidates`, `configuration_candidates`, `exact_configuration_resolved`, `inference_status`, `parent1_supported`, `parent2_supported`, `observed_parent_count_minimum`, `observed_parent_count_maximum`, `final_state_call`, `release_evidence` |
| `pedigree/parent_state_calls.csv` | `sample`, `selected_parent_state`, `local_winner_parent_state`, `observed_parent_count`, `local_observed_parent_count`, `inference_status`, `dag_displaced`, `graph_conflict`, `order_restricted`, `graph_direction_resolved_alternative`, `selected_parent_role_probability`, `released_state_call`, `final_state_call`, `release_evidence` |
| `pedigree/search_diagnostics.csv` | `sample`, `eligible_parents`, `scored_m2_pairs`, `m2_panel_parents`, `screen_boundary_rank`, `screen_boundary_gap`, `omitted_parent_count`, `strongest_omitted_parent`, `parent1_screen_rank`, `parent2_screen_rank`, `selected_parent_at_screen_boundary`, `m2_panel_capped` |
| `pedigree/chromosome_summary.csv` | `contig`, `component_count`, `scored_component_count`, `informative_markers`, `omitted_reason`, `configured_morgans` |
| `pedigree/cell_items.csv` | `source_table`, `sample`, `parent`, `child`, `column`, `item`, `value` |
| `recombination/coverage.csv` | `contig`, `parent`, `child`, `parent_slot`, `left_bp`, `right_bp`, `component` |
| `recombination/crossovers.csv` | `contig`, `parent`, `child`, `parent_slot`, `left_bp`, `right_bp`, `left_origin_probability`, `right_origin_probability`, `joint_endpoint_probability_lower_bound`, `component`, `reported_left_bp`, `reported_right_bp`, `in_reversed_segment` |
| `recombination/junctions.csv` | `contig`, `locus`, `left_bp`, `right_bp`, `calls_left_bp`, `calls_right_bp`, `calls`, `parents_with_calls`, `odd_meioses`, `decidable_meioses`, `switch_fraction`, `flip_adjusted_switch_fraction`, `hotspot_ceiling`, `mixed_parents`, `all_or_none_parents`, `parents`, `children`, `mixing_log_lr`, `paired_locus`, `paired_odd_meioses`, `pairing_log_lr`, `pairing_tests`, `junction_log_lr`, `flagged`, `interpretation`, `nearest_supplied_breakpoint`, `breakpoint_distance_bp`, `pairing_search` |
| `recombination/junction_members.csv` | `contig`, `locus`, `column`, `item`, `value` |
| `recombination/map.csv` | `contig`, `left_bp`, `right_bp`, `crossover_count`, `exposure_meiosis_bp`, `expected_crossovers`, `called_exposure_meiosis_bp`, `called_rate_c_m_per_mb`, `covered_bp`, `effective_meioses`, `rate_c_m_per_mb`, `c_m_on_covered_bp`, `cumulative_observed_c_m_at_right` |
| `recombination/meioses.csv` | `contig`, `parent`, `child`, `parent_slot`, `released_chain_bins`, `followed_chain_bins`, `unresolved_chain_bins`, `called_crossovers`, `expected_crossovers`, `exposure_meiosis_bp` |
| `recombination/summary.csv` | `contig`, `meioses`, `observable_meioses`, `crossovers`, `expected_crossovers`, `unresolved_bins`, `exposure_meiosis_bp`, `covered_bp`, `cumulative_observed_c_m`, `uncovered_bins`, `order_breakpoints`, `order_breakpoint_masked_sites`, `junction_loci`, `junction_loci_flagged`, `family_phase_converged`, `elapsed_seconds` |
| `relatedness/families.csv` | `sample`, `family`, `family_support`, `parent_slot1`, `parent_slot1_support`, `parent_slot2`, `parent_slot2_support` |
| `relatedness/half_sib_links.csv` | `family_a`, `family_b`, `gain` |
| `simulation/truth_pedigree.csv` | `sample`, `cohort`, `parent1`, `parent2` |
| `founder_refit/summary.csv` | `contig`, `components`, `founder_rows`, `sites`, `called_alleles`, `changed_alleles`, `ambiguous_alleles`, `filled_alleles`, `changed_inference_alleles`, `changed_sites`, `median_changed_gain_nats`, `excluded_samples`, `guard_sites`, `yield_changed_alleles`, `yield_reversed_alleles` |
| `founder_refit/excluded_samples.csv` | `contig`, `item`, `sample` |
| `founder_refit/site_miss.csv` | `contig`, `position`, `direction`, `rate`, `loss_weight` |
| `founder_refit/site_miss_fit.csv` | `hard_rate`, `ordinary_share`, `loss_share`, `conversion_share`, `misfit_share`, `balance_share`, `log_likelihood`, `eligible_sites`, `hard_sites`, `alt_loss_sites`, `ref_loss_sites`, `conversion_sites`, `misfit_sites`, `balance_sites`, `share_iterations`, `share_kkt_gap`, `share_guard_reached`, `homozygote_factor` |
| `family_phase/summary.csv` | `contig`, `samples`, `sites`, `components`, `sweeps`, `settled`, `objective`, `junction_candidates`, `withheld_joins`, `tie_breaks`, `called_alleles`, `phased_heterozygotes`, `unphased_heterozygotes`, `phase_sets`, `elapsed_seconds` |
| `ties/decisions.csv` | `contig`, `stage`, `records`, `kind`, `decisions`, `inside_tie`, `wide`, `boundary` |

Three pedigree columns are conditional. The relationship and candidate tables
(`relationships`, `partial_relationships`, `complete_relationships`, `candidate_sets`)
insert `parent_slot_basis` immediately after `parent2` when their rows carry a slot
assignment. `contamination_tier` is written in the three relationship tables and in
`painting/sample_switches.csv` when the run published its contamination decision. Every
pedigree table of the budgeted release except `pedigree/cell_items.csv` ends with
`regime`. A finished run therefore writes `pedigree/relationships.csv` with these columns:
`sample`, `parent1`, `parent2`, `parent_slot_basis`, `parent_state`, `observed_parent_count`, `inference_status`, `release_evidence`, `relationship_basis`, `contamination_tier`, `regime`.

Assembly-search columns are the first-seen union across contigs as well as
records. Its prefix is always present. The closing-record fields and their
meaning are listed above. The event-specific columns are the fields of the event
kinds a run recorded, so their set differs between runs and the file's own header
is the authority. They include:

`accepted`, `alternatives`, `branch_k`, `branch_ll`, `certified`, `change`, `changes`, `complete`, `continued`, `cycle_excluded`, `cycle_excluded_panels`, `exact`, `kind`, `minimum_switches`, `objective`, `observed_panels`, `panel`, `panel_size`, `panels`, `proposed_paths`, `reason`, `replay_choices`, `representative_prior`, `represented_paths`, `resolved`, `source`, `source_choices`, `source_decision`, `source_replay_complete`, `source_search_certified`, `stage`, `status`, `survivors`, `unresolved_search`, `values`.

Each event keeps its recorded operand value; a field absent from a record is an
empty cell. Nested object keys inside these CSV cells retain their original names.

<!-- output-columns:end -->

## D7: evaluation outputs

`evaluation/summary.json` and five CSVs are written only by evaluation of simulated
truth. The CSVs are `chromosomes.csv`, `phase_groups.csv`, `founders.csv`,
`founder_components.csv`, `founder_matches.csv`. Columns are the first-seen union
of keys from actual rows: unavailable stages contribute no columns; a missing key
in one row is blank; an empty row list is a single newline. Rows follow manifest
contig order, then stage/group/component/match order. Truth is used only here,
never by inference. See the [evaluation method](../methods/evaluation.md) for the
founder, ancestry and map metrics.

### summary.json

Keys, in order. Undefined values are null; NaN is an error.

| Key | Meaning |
|---|---|
| `seed` | The simulation's realised seed |
| `samples` | Number of analysed samples |
| `pedigree` | Null, or the genome-wide released pedigree comparison below; it stays genome-wide when contigs are restricted |
| `chromosomes` | The `chromosomes.csv` rows |
| `phase_groups` | The `phase_groups.csv` rows |
| `founders` | The `founders.csv` rows |
| `requested_stages` | The `--stages` values as given |
| `checkpoint_root` | The evaluated run's resolved checkpoint root |
| `phase_set_metric` | `released_phase_v3`, the version of the phase definitions below |
| `skipped` | `CONTIG/stage` entries that automatic selection skipped because the product was not complete |
| `phase_totals` | Per parent group: `samples` (the group's size, kept once), the nine phase counts summed over contigs, `phased_share` recomputed from the sums, and `phase_set_n50_bp`, `released_phase_set_n50_bp` over the concatenated spans of all contigs |
| `totals` | `total_alleles`, `called_alleles` and the nine phase counts summed over contigs, `phased_share` recomputed, and the `all` group's genome-wide N50s (0 without phase) |
| `interpretation`, `segment_and_long_range_interpretation` | Fixed text that states how the counts are to be read |

The `pedigree` object compares released pedigree calls with the true pedigree
restricted to analysed samples; a parent outside them is not an observable edge.
All released edges, including partials, are matched by sample name, ignoring slot order. A second-parent
set earns count credit when both parents are sampled, and earns joint credit only when the anchor and
membership are also right. It never earns exact-configuration credit. Only the named anchor counts
toward the edge totals and the phase parent groups.

| Key | Meaning (counts) |
|---|---|
| `issued_configurations` | Number of complete answers by issued state, including zero |
| `exact_by_state` | Number of complete answers with the right count and names by issued state |
| `second_set_answers` | Number of joint assertions with one named anchor and a second-parent set |
| `undirected_pairs` | Parent-child relationships with no assigned direction |
| `correct_undirected_pairs` | Such pairs with a direct relationship in either direction in the simulation truth |
| `correct_set_counts` | Joint assertions on targets with exactly two observed parents |
| `correct_set_anchors` | Joint assertions with a correctly named anchor, irrespective of the count |
| `set_complement_trials` | Joint assertions with both the observed count and anchor correct |
| `correct_set_answers` | Whole statements with two observed parents, the right anchor and the other in the set |
| `set_candidates` | Total alternative memberships across joint assertions, for computing mean set size |
| `partial_answers` | Supported individual answers without an exact count |
| `correct_partial_answers` | Partial answers naming a true parent, scored separately from complete answers |
| `unresolved` | Targets with neither a count nor a named edge |
| `exact_configurations` | Samples whose called parent state and exact parent set equal the truth |
| `correct_parent_states` | Samples whose called state (`zero_observed_parents`, `one_observed_parent`, `two_observed_parents`) equals the true one; an unresolved call is never correct |
| `expected_states` | Object: the number of samples in each true state |
| `true_edges` | True parent-to-child edges between analysed samples |
| `correct_edges` | Called edges that are true |
| `extra_edges` | Called edges that are not true |
| `missing_edges` | True edges that were not called |

### chromosomes.csv

One row per evaluated contig. Phase columns are present when family phase was
evaluated, map columns when recombination was; the two N50 columns come last
because the summary step adds them.

| Column | Present | Meaning and unit |
|---|---|---|
| `contig` | always | Contig name |
| `sites` | always | Simulated truth markers on the contig |
| `total_alleles` | phase | Sample-site allele cells, 2 × samples × sites |
| `called_alleles` | phase | Released allele calls that are not missing |
| `called_fraction` | phase | `called_alleles` / `total_alleles` |
| `structurally_absent_cells` | phase, simulated structure | Sample-site cells inside a deletion the sample carries on a homologue; scored as uncalled |
| `site_qc_removed_sites` | phase, simulation with site QC | Truth sites the site filter removed (also summed in the totals); every allele, genotype and phase count and share is then over the kept sites only |
| `qc_removed_positions` | `evaluate --truth` (observation package) | The truth positions absent from the run's analysed sites (a JSON list, empty when none), counted by `site_qc_removed_sites` |
| `called_genotypes` … `released_phase_sets` | phase | The nine phase counts defined [below](#phase-sites-and-switch-events-are-separate-metrics), summed over samples |
| `phased_share` | phase | `phased_true_heterozygotes` / `correct_true_heterozygotes`; empty when the denominator is zero |
| `called_intervals_at_rearrangement_switch` | map, simulated structure | Called intervals on true edges with no true crossover but a reference-axis switch made by a rearrangement (an inversion's or misordered segment's breakpoint) |
| `true_crossovers_in_inferred_exposure` | map | True crossovers of called edges that are true edges, inside those edges' informative spans |
| `expected_crossovers_on_correct_edges` | map | Sum of expected crossovers over called edges that are true edges |
| `correct_edge_exposure_meiosis_bp` | map | Summed exposure of those edges, bp × meioses |
| `inferred_edges_absent_from_truth` | map | Called meiosis edges that are not true edges; they are not scored |
| `called_crossovers_on_correct_edges` | map | Called crossover intervals on true edges |
| `called_intervals_containing_true_crossover` | map | Of those, intervals `(left, right]` containing a true crossover |
| `called_interval_hit_rate` | map | The ratio of the two previous counts; empty without calls |
| `reported_intervals_containing_true_crossover` | map | The same count for the reported intervals `(low, high]` |
| `reported_interval_hit_rate` | map | The reported-interval ratio; empty without calls |
| `called_interval_median_width_bp` | map | Median called-interval width, bp; empty without calls |
| `reported_interval_median_width_bp` | map | Median reported-interval width, bp; empty without calls |
| `phase_set_n50_bp` | phase | N50 of scored phase-set spans (first to last scored site), bp; 0 without a positive span |
| `released_phase_set_n50_bp` | phase | N50 of released phase-set spans, bp |

### phase_groups.csv

One row per contig and parent group, groups in the order `all`, `parents0`,
`parents1`, `parents2`; the parent groups exist only when the run has a pedigree
product, and group samples by their number of released parent edges.
Columns: `contig`, `parent_group`, `samples` (samples in the group), the nine phase
counts, `phased_share`, `phase_set_n50_bp`, `released_phase_set_n50_bp`, with the
meanings above restricted to the group's samples.

### founders.csv

One row per contig and evaluated founder stage. Columns, in order:

1. `contig`, `stage`, `components`, `markers`, `reconstructed_markers`,
   `uncovered_markers`, `min_founder_rows`, `max_founder_rows`, `truth_founders`,
   `truth_alleles`, `represented_truth_alleles`, `absent_truth_alleles`;
2. the component sums `called_alleles`, `missing_alleles`, `called_allele_errors`,
   `one_to_one_called_allele_errors`, `matched_called_alleles`,
   `unmatched_founder_rows`, `unmatched_truth_founders`, `unmatched_called_alleles`,
   `truth_to_panel_errors_missing`, `represented_matched_called_alleles`,
   `represented_matched_called_errors`, `absent_matched_called_alleles`,
   `absent_matched_called_errors`, `represented_truth_to_panel_errors_missing`,
   `absent_truth_to_panel_errors_missing`;
3. `called_errors_per_million`, `one_to_one_errors_per_million`;
4. `segment_allele_errors`, `segment_label_switches`, `chimeric_segment_charges`,
   `split_charged_segment_cost`;
5. copy strata, `STRATUM_copy_COUNT` for each stratum `absent`, `single`, `multi`
   and count `truth_alleles`, `correct`, `wrong`, `missing` (stratum-major);
6. identity continuity, `identity_KIND_VERDICT_STRATUM` for kind `direct`, `gap`,
   verdict `correct`, `wrong` and stratum `absent`, `single`, `multi`, then
   `identity_flagged_correct`, `identity_flagged_wrong`, `identity_labelled_cells`,
   `identity_coverage_pairs_single`, `identity_coverage_covered_single`,
   `identity_coverage_covered_unflagged_single`, the same three for `multi`, and
   `identity_windows`.

At chromosome level, uncovered markers add every truth founder's alleles there to
`truth_to_panel_errors_missing` and its represented/absent parts.

### founder_components.csv

One row per contig, stage and component. Columns, in order: `contig`, `stage`,
`component`, `first_position`, `last_position`, `founder_rows`, `truth_founders`,
`markers`, `called_alleles`, `missing_alleles`, `called_allele_errors`,
`one_to_one_called_allele_errors`, `matched_called_alleles`,
`unmatched_founder_rows`, `unmatched_truth_founders`, `unmatched_called_alleles`,
`truth_alleles`, `truth_to_panel_errors_missing`, `represented_truth_alleles`,
`absent_truth_alleles`, `represented_matched_called_alleles`,
`represented_matched_called_errors`, `represented_truth_to_panel_errors_missing`,
`absent_matched_called_alleles`, `absent_matched_called_errors`,
`absent_truth_to_panel_errors_missing`, `segment_allele_errors`,
`segment_label_switches`, `chimeric_segment_charges`, `split_charged_segment_cost`.

### founder_matches.csv

One row per one-to-one match, in panel-row order: `contig`, `stage`, `component`,
`founder` (the panel row as text), `predicted_row`, `truth_founder`,
`called_alleles`, `errors`, `missing` (the row's calls, mismatches against the
matched truth founder, and missing calls).

### Founder metric definitions

All values are allele counts unless stated. A panel row is compared with the true
founder haplotypes at the component's markers.

| Column | Meaning |
|---|---|
| `components`, `founder_rows`, `min_founder_rows`, `max_founder_rows` | Evaluated components; rows of one component; the fewest and most rows of any component |
| `markers`, `reconstructed_markers`, `uncovered_markers` | Truth markers (per component: the component's markers); those inside a component; those outside every component |
| `first_position`, `last_position` | The component's first and last marker, bp |
| `truth_founders`, `truth_alleles` | True founder haplotypes F; F × markers |
| `represented_truth_alleles`, `absent_truth_alleles` | True founder alleles at markers where the founder is, or is not, carried by a sampled homologue |
| `called_alleles`, `missing_alleles` | Called and missing panel cells |
| `called_allele_errors` | Mismatches of each row against its nearest truth founder (nearest-row errors) |
| `one_to_one_called_allele_errors` | Mismatches under a one-to-one row-to-founder assignment minimising errors plus missing calls; exact ties are broken by row content |
| `matched_called_alleles`, `unmatched_called_alleles` | Called alleles in matched and unmatched rows |
| `unmatched_founder_rows`, `unmatched_truth_founders` | Rows without a founder, and founders without a row, under that assignment |
| `truth_to_panel_errors_missing` | One-to-one errors plus missing calls of matched rows plus every allele of unmatched founders |
| `represented_…`, `absent_…` | The same matched counts split by whether the true allele is represented |
| `called_errors_per_million`, `one_to_one_errors_per_million` | 10⁶ × errors / called alleles (nearest-row) or / matched called alleles (one-to-one); empty when the denominator is zero |
| `segment_allele_errors`, `segment_label_switches` | Errors and label switches when each row is labelled segment-wise, a switch costing `evaluation.parameters.SEGMENT_SWITCH_COST` mismatches |
| `chimeric_segment_charges` | `called_allele_errors` − `segment_allele_errors` |
| `split_charged_segment_cost` | Segment errors plus the switch cost for every switch and for one switch per row at each component start after the contig's first; it never falls when a component is cut |
| `STRATUM_copy_COUNT` | One-to-one correct, wrong and missing alleles (and the truth total) of alleles whose true founder has no (`absent`), one (`single`) or several (`multi`) sampled copies |
| `identity_*` | Continuity assertions on a fixed truth-marker window grid: a row labelled with founders in consecutive windows asserts continuity, correct when the labels agree; `direct` for adjacent windows, `gap` across unlabelled windows; flagged assertions lie at a row's identity flag; coverage pairs are eligible window pairs of a founder, covered when one row holds it in both |
| `identity_window_sources_median` | Median over the fixed identity truth windows of distinct stable source IDs carried anywhere by cross-founder mosaics in each window |
| `identity_window_sequences_median` | Median over those windows of distinct complete cross-founder allele sequences; different source IDs may have identical sequences |
| `identity_set_labelled_cells` | Labelled row-window cells under the set-valued cross-founder rule |
| `identity_set_size_median` | Median founder-set size among labelled cells |
| `identity_set_direct_correct`, `identity_set_direct_wrong` | Adjacent labelled-window assertions with intersecting or disjoint founder sets |
| `identity_set_gap_correct`, `identity_set_gap_wrong` | Assertions across unlabelled windows with intersecting or disjoint founder sets |
| `identity_set_coverage_pairs`, `identity_set_coverage_covered` | Eligible founder-window pairs and pairs held by one row throughout the labelled intervening windows |

The two `identity_window_` diversity columns use all truth markers, including the
last partial 100-marker window, and are repeated for each founder stage. They use
only founder mosaics and rebuilt founder alleles; predictions, sample selection
and quality-control removal do not change them.

Represented ancestry means present in a sampled homologue, not independently
identifiable. The [evaluation method](../methods/evaluation.md) states the window
labelling and coverage rules with their named parameters.

### Phase sites and switch events are separate metrics

A scored site has both alleles called, the correct unordered genotype, true
heterozygosity, membership in a phase set, and released displayed orientation.
Genotype errors and unphased heterozygotes are not scored phase sites and do not
split a set. A released set uses called heterozygosity and phase availability
without checking truth: a call 0|1 against truth 0/0 gives one genotype error, one
released set and zero scored sets.

| Metric | Unit and definition |
|---|---|
| `called_genotypes` | Sample-site cells with two called alleles |
| `genotype_errors` | Called genotypes with incorrect allele sum |
| `correct_true_heterozygotes` | Correctly called true heterozygotes |
| `phased_true_heterozygotes` | Scored phase sites |
| `set_aligned_errors` | Sites on the minority orientation within each scored set, summed |
| `switch_errors` | Orientation changes between consecutive scored sites within a set |
| `long_switches` | Orientation changes between consecutive retained runs; runs shorter than `evaluation.parameters.LONG_SWITCH_MIN_RUN` scored sites are ignored |
| `phase_sets`, `released_phase_sets` | Sets with a scored site, or a released called heterozygote, respectively |
| `phase_set_n50_bp`, `released_phase_set_n50_bp` | N50 of first-to-last scored/phased-heterozygote spans; zero with no positive span |
| `phased_share` | Scored sites divided by correct true heterozygotes |

Worked examples of orientation relative to truth, all in one set:

| Orientations | Scored sites | Site errors | Switch events | Long switches |
|---|---|---|---|---|
| `0 0 0 1 1 0 0 0 0 1` | 10 | 3 | 3 | 0 |
| 30 zeros, 2 ones, 25 zeros, 21 ones | 78 | 23 | 3 | 1 |
| Alternating at every site, length n | n | floor(n/2) | n − 1 | 0 for runs below the long-run threshold |

Parent groups `parents0`, `parents1`, `parents2` count individually named incoming
edges in the inferred pedigree. A second-parent set contributes one named link
and places the child in `parents1`, even though both parents are present.
The `all` group includes every sample. Grouping uses no truth or cohort labels.

## D8: simulation records

These are checkpoint products, not loose output tables: run-level
`simulation/manifest`, and per-contig `simulation/reads`, `simulation/truth`.
Their schema is 2. The manifest binds state, requested/realised seed, contigs,
source identity, analysed sample IDs and observed/generated pedigree tables.
Reads store positions int64[L] and AD counts int32[N,L,2]. Truth stores compact
source haplotypes and their stable IDs, cross-founder mosaics, diploid sample
alleles, both cross-founder and source paintings, inherited flips, reference
orientation and true float crossovers. Painting bounds are half-open marker-index
intervals. Optional missed-cell and systematic-site masks are published with truth
before reads mark completion; the missed cells are the only cells reported in
reference blocks. The manifest also stores stock pedigrees,
selected individuals and population names.
The generated [record reference](../reference/records.md) lists their fields.
Explicit-pedigree sex and generation descriptions are stored as truth metadata;
no inference step reads them. `simulation/truth_pedigree.csv` is the public summary.

## D9: founder templates

`CONTIG.npz` contains `positions` int64[L], strictly increasing positions, and
`alleles` int8[H,L] in REF/ALT coding or `allele_probabilities`
float64[H,L,2]. Unknown alleles (-1) require the explicit draw policy. Consecutive
haplotype rows form diploid founders, so H is even. Templates supply founder
material to simulations; they do not contain inferred family labels. A coalescent configuration generates its panel internally and stores stable source IDs with compact rows.

## D10: observation packages

`haplotypes observations CONFIG --output DIR` writes one immutable package:

| File | Meaning |
|---|---|
| `observations.bcf` | Indexed multi-contig REF/ALT AD observations, including zero-depth and monomorphic sites |
| `observations.bcf.csi` | BCF coordinate index |
| `inference.toml` | Every setting outside `[simulation]`, explicit, for a VCF run of the package, with `run.stop_after` empty |
| `truth/manifest.json` | Generator version, truth schema, stock records, sample/site axes and content bindings |
| `truth/contig_INDEX.npz` | Pickle-free truth record; INDEX is a six-digit contig ordinal starting at 000000 |

The BCF header declares source `synthetic-observations` and each contig's full
producer length (the last marker position for file sources). Truth stays outside
the header. After moving a package, use `--set input.vcf=PATH/observations.bcf`
to point at its BCF; absolute paths and paths relative to the working directory
are accepted. Override copied map and interval file paths in the same way.
CLI overrides retain the content binding of `inference.toml`; copied tables
are also content-bound. `haplotypes evaluate RUN
--truth DIR/truth` checks bindings and scores the full founder truth grid; phase
and genotype truth use the retained site and sample axes, with the removed sites
reported in the same `chromosomes.csv` columns as a native evaluation (`sites`,
`site_qc_removed_sites`) plus `qc_removed_positions`.

## Results readers

Use `haplotype_reconstruction.results.open_results` to obtain a `Results` reader.
Its methods expose checked products such as evidence, relatedness, pedigree,
painting, refit, phase, recombination and released sites. Readers derive expected
identities from the manifest/upstream bindings and decode only requested items;
they do not trust a product's own claimed identity or completion marker.
Absent optional products return the documented optional result; incompatible
schema or derivation is an error. `stage_panels` supplies original component/row
axes for evaluation, including founder refit; the export release is a distinct
view with carrier/ambiguity withholding and segment-local row names.
`painting(contig)` returns the published painting calls (the release at the shared
release posterior, the calls of `painting/sample_segments.csv`); `painting(contig,
evidence=True)` returns the evidence release that the founder refit, the pedigree and
the family phase read.
`haplotype_reconstruction.results.pair_sharing.pair_sharing(results, genetic_maps)` computes the
pair-sharing product (PR20) from the published paintings for one contig or the included contigs; the
caller supplies the run's configured maps, whose identities must equal the bound ones, and lengths are measured on
the run's working map (with an adopted `rate_estimate = "adopt"` estimate, [rl20](../methods/relatedness.md#rl20),
it is the fallback rate of contigs without a map file and beyond map files' knots).


Collection-file schemas are generated alongside the parent columns:
`painting/assembly_search_shadow_alternatives.csv`, `painting/assembly_search_items.csv`,
`pedigree/cell_items.csv`
and `recombination/junction_members.csv`. Each has its header even with no items.

### Painting calibration

The `read sharing (diagnostic)` section of `painting/calibration.json` reports the all-sample library and every
distinct accepted split membership across the analysed contigs. It includes the library count fields, T, winning length and approximate conditional p-value. The run record
`painting/read_sharing_diagnostic.json` holds the derivation and the full diagnostic. Each library has its canonical
sample indices, publication origins, sample and contributing-contig counts, T, approximate conditional p-value,
winning length in bp on the run's configured read-state grid and T with each contributing contig omitted. A null value indicates insufficient information.
The approximate conditional p-value is invalid against regional depth-intensity variation (independent-read
simulations with regional depth variation gave p = .0047 and .0066). The scan feeds only this report.
See [read sharing in evidence](../methods/evidence.md#read-sharing-diagnostic).

`painting/calibration.json` contains the common outlier rate (`robustness_epsilon`), the sample rates
(`sample_rates` in `sample_ids` order), and the shared misread rate (`allele_misread`). The
observed-information correlation (`eps_d_correlation`), the two starts and their rate-space scores,
and the between-start agreement describe the joint fit. `sandwich` reports conditional sampling
intervals and standard errors with all libraries clustered together by physical genomic block (`50` kb and `500` kb,
`SANDWICH_WINDOWS_BP`) within each contig.
`allele_misread_se` repeats the misread standard error at the physical `500` kb (`500,000` bp,
`SANDWICH_WINDOWS_BP[-1]`) block scale.
`allele_misread_at_bound` and `epsilon_at_bound` flag active bounds. A boundary rate has no sandwich
standard error. Its nominal one-sided 95% interval under the independent-cell likelihood appears
under `boundary_profile`, with `d` for misread and `epsilon` for the common outlier rate. The endpoint
uses `2 × ΔNLL = 2.70554`. Coverage can be far below nominal with shared reads. The round-2 stress
case put an upper bound of 18.13% on coverage of the misread interval.
An unresolved split (`unresolved`) keeps the better-NLL rates for downstream work. Each pair of
endpoints in `sample_rate_profile` gives the library's conditional likelihood range at the same
deviance, with misread and other library rates fixed. `sample_rate_unresolved` flags libraries with
no rate information or an unresolved split, and `sample_rate_at_top` is a diagnostic report flag for
libraries whose conditional range reaches `exclusion_epsilon_flag` (`0.03`; diagnostic-only flag;
no downstream scientific stage reads it).
The record also includes
the pilot rate and reference fold timings.
The two painting strengths (`confidence_divisor` and `path_divisor`) and their corresponding
correlations are published with the divisor objectives and durations.
`painting/calibration_divisor.csv` has `contig`, `divisor`, `fold`,
`log_predictive_density`, `path_score`, `cells`, `selected` and `selected_path`. The pooled rows
use `contig=RUN` and `fold=-1`. Only the calibration without the read state fits divisors (from
`divisor_grid`). With the read state both divisors are fixed settings, so the divisor table has its
header only. A single-value grid also skips fitting. The values in use always appear in the JSON
and `painting_model.csv`.
`painting/calibration.json` records the run's effective `foreign_read_share`: the declared value, or zero when it
is below 0.0001.
`painting_model.csv` also includes `emission_divisor` and `path_divisor`, the run's confidence and path
divisors per full reference window.
