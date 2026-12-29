# Chromosome assembly in the development build

This page documents the current consumer of [selected local panels](haploom-discovery.md).
Module 7 is still under development. The file and recovery checks below
cover the interface. They do not establish chromosome-scale accuracy or
complete coverage of the planned assembly and refinement capabilities.

## Run and inspect

Run the small public example from the checkout root. Use new output
directories for the copy and report.

```sh
bin/haploom run docs/examples/observed.toml --output asm-study --stop-after assembly --cores 2 --memory-limit 2GiB
bin/haploom status asm-study --json
bin/haploom assembly asm-study --contigs chr1 --cores 2 --memory-limit 2GiB
bin/haploom copy asm-study --through assembly --contigs chr1 --output asm-copy --cores 1 --memory-limit 2GiB
bin/haploom report asm-copy --stage assembly --contigs chr1 --output asm-tables --cores 1 --memory-limit 2GiB
```

The run receipt includes per-chromosome entries under `assembly`.
The standalone assembly command returns the per-chromosome results.
An existing workspace can continue from its upstream checkpoints.
The application uses the shared CPU and memory budget for chromosome
work, sample batches, local reselection and checkpoint buffers. A
component that needs more local rows can request a larger reservation.
The caller keeps all committed components.

```python
from haploom import open_results

with open_results("asm-study") as results:
    with results.assembly("chr1", flags_only=True) as flags:
        print(flags)
    with results.assembly("chr1") as assembly:
        print(len(assembly.components), len(assembly.segments))
```

The first context reads identity annotations without loading chromosome
matrices. The second opens the complete committed result under its memory
grant. See the [Python API](../haploom/api.py) and
[execution guide](haploom-execution.md) for budget and reuse controls.

## What the calculation uses

A sample observed on both sides of a gap can connect local panels. This
allows a proposed connection but does not prove a common identity.
The likelihood uses the raw conditional ALT probabilities and orientation
groups of the scored local rows. The shared single-redraw probability
contributes once at a site. With failure probability φ and K local rows,
each row has a φ/K chance of being redrawn. Copies of the same row share
that draw. A comparison that splits a local row recomputes the row count
for the proposed partition. The same sign uncertainty can still affect
both resulting rows.

For a proposed set of K founder paths, the [forward calculation](../haploom/path_sum.py)
sums the probabilities of the possible ordered diploid histories for
each sample. A history includes both parental copies and the latent
read orientation. With a distance d in Morgans, a copy redraws with
probability 1 − exp(−2d). The factor two is a working scale of two
meioses for an F2 homologue. A redraw can select the same path. This
model does not estimate a generation label or a crossover rate.

A complete panel comparison adds the sample log likelihoods, a frequency
adjustment and the log prior for the unordered paths, including shared
dictionary labels. Its founder count term is −log(K(K+1)). The prior
1/(K(K+1)) equals 1/K − 1/(K+1), so it sums to one over positive counts
and does not single out a particular cross size. The frequency adjustment
uses Jeffreys' prior for the categorical redraw distribution, giving half
a count to each named path. Its use with expected draw counts gives a
variational bound. The fit sums over histories conditional on fitted
frequencies. It does not integrate exactly over all frequencies, panels
and pedigrees together.

The copying frequencies are fitted from expected path starts and
redraws. After the first update a bounded secant step uses the last
two updates to speed convergence. The method checks the original
fixed-point residual at every step and keeps the best observed panel
score. If the final point converges and ties the best score within the
existing comparison tolerance, the final point wins. An earlier
point with a higher score beyond that tolerance remains selected.
In the selection, search and decision records, `updates` is the one-based
sweep selected for its score and `converged` describes that point.
`sweeps` counts all evaluations of that fit and `terminal_converged`
reports whether the final one met the same tolerance. A false terminal
flag means the 16-sweep allowance was exhausted. A recorded panel
without stopping diagnostics has null values for these two fields.
Verification still uses the retained point and the existing omission check.

At a site, the refit evaluates joint allele assignments within two
changes of a proposed configuration and its complement. It also
tests linked reversals. If a different configuration has uniquely
stronger support, the refit expands the same neighborhood around it.
Each assignment contributes once. With at most five distinct bits
the initial neighborhoods cover all possibilities. Beyond that size
unexamined assignments contribute through an approximation. Marginal
confidence can be overstated when many alternatives have weak support.

A frequently transmitted recombinant can look like another founder.
The [sequence comparison](../haploom/path_novelty.py) gives all its
carriers one shared mosaic of the other proposed founders as an
alternative explanation. It integrates a common Poisson redraw rate
over a unit-mean exponential prior. Conditional on at least one redraw,
the probability of m redraws is 2⁻ᵐ for m ≥ 1. Their locations follow
relative genetic distance. A plateau permits no redraw and an entirely
flat chromosome uses an intact donor. The numerical integral uses 16
Gauss–Laguerre points. This is a model of the competing sequence,
separate from the rate used to trace ancestry in offspring. A composite
score can favor the wrong count when different inherited segments
recur in the same families.

For example, an unobserved parent may carry a chromosome made by
joining the left part of A to the right part of B. Conditional on
that chromosome and the same later transmissions, the offspring's
read probabilities are identical if it was already present in a
founder. More offspring can establish its sequence without identifying
its origin. An allele absent from all proposed donors can distinguish
the explanations. Repeated copies of a single junction cannot do so
on their own. The assembly likelihood sums over each sample's possible
copy histories. It does not integrate the unobserved family tree.
Consequently a prolific parent's recombinant can still appear as a
founder, or an alternative link can receive excessive support.

Assembly groups the starting dictionaries into disjoint spans. Each
span becomes a child at the next level, continuing until one component
remains or the evidence no longer supports a join. A shared sequence
can serve more than one parent. A local row can also go unused.
The [mesh](../haploom/path_mesh.py) uses the likelihood at each child's
genetic midpoint, retaining its markers and the two possible read
orders. It estimates links along chains at different spacings.
Both search directions initially keep up to 32 histories per endpoint.
This is the number of histories competing to reach a local name, not
an estimate or ceiling on the number of founders. A heavily reused name
can receive more space as the search widens. Overlapping links nominate
sequences only.

The mesh and the carrier profiles each propose a panel. Both get
the same fixed-count repair before a proposed deletion. A deletion
can remove the very sequence needed for a later repair. Conversely,
changing a join can obscure a good deletion. If a repair is still
improving at its last allowed change, keep the current proposal
and let the next sweep also propose a count. This bounds the search
at four starting arrangements per span. Identical arrangements share
one fit. The extra proposal supplies no extra evidence. A sample
can carry a recombinant, so an observed complete word does not
automatically enlarge the starting panel. The signed chromosome
likelihood evaluates each new arrangement on the original observations.
No join inherits a smaller span's score as additional evidence.

A reduction can drop one complete word or change which name is
redundant along the chromosome. For example, if the left arm of
row A and the right arm of row B belong together, retain both by
dropping B on the left and A on the right. Other rows continue
unchanged. The [reduction search](../haploom/path_projection.py)
uses the same neighboring observations to propose a single change
per ordered pair and a chain with any number of changes. A single
change can preserve distant linkage that the best local chain loses.
At width K it fits all whole omissions and up to K single changes,
keeping tied proposal groups together, plus the chain. Each distinct
proposal competes on the full signed likelihood and shared label
prior. The local scores supply no additional evidence.

If neighboring evidence ties within numerical tolerance, the chain
keeps the fewest changes of redundant name. This ranks proposals.
Distinct full fits that tie remain unresolved. A late splice can
create a stronger transmission set after a founder count has been
chosen. Retain the leading wider proposal within each explored
arrangement and across their pooled nominations. Reducing a stronger
proposal need not yield a stronger smaller set. Compare the distinct
reductions at the lower count. The best can challenge the chosen
count if it improves the complete fit. Both counts then
get the same opportunity to explain a shared transmitted word.
The smaller set must also improve that comparison before the count
changes. A weak private word on a temporary arrangement does not by
itself overturn the established count.

A temporary panel needs the packed pair transfers for a fit. The
full search also keeps two flanks. A temporary price can therefore
use a wider panel within the same four pair planes, provided its
per-worker scratch fits the grant. Both widths include the unnamed
copy. The winning panel must still fit the complete reservation before
the next search begins. An oversized request returns to the common
controller without changing the candidates or their scores.

When the searches finish at different counts, assembly tests
increases in order. The same admission rule applies to splits,
intervening counts, revisited counts and the largest proposed count. Group arrangements
with identical local copy counts and retain the best supported phase
of each group. Evaluate those representatives in descending order of
the complete score. A frequent inherited word can rank ahead of a
different candidate that contributes private sequence. If the first
candidate fails the private test, the next distinct membership is
still assessed. Stop once the remaining scores cannot beat an eligible
arrangement. Each increase must improve the whole fit and have private
support. Ties remain unresolved.

The [chromosome search](../haploom/path_search.py) uses one probability
law for a complete set of paths and for specifying one path given the
others. At a boundary between local dictionaries, group the paths with
the same incoming label. The label can reflect temporary coincidence or
common inheritance. The two hypotheses have equal prior weight for
each incoming group. This is the maximum-entropy distribution on those
two alternatives when neither is preferred. The weight is an assumption
about dictionary labels. It says nothing about the fraction of related
offspring or the correlation between two samples. In the first case each path
draws a destination uniformly. In the second, the group draws one uniform
destination, then each member independently redraws with the map's
redraw probability. This allows two paths to continue sharing while a
third leaves. A singleton or a full redraw gives uniform destinations.

Within each dictionary a path keeps its label or redraws uniformly.
Average the two directions once for the whole panel. Removing a specified
path leaves the same law on its peers, because summing over that path's
draws leaves each common destination unchanged. The probability of its
sequence given the other paths is therefore the joint probability divided
by the probability of the remaining paths. This prediction allows a path
to coincide with another. A proposed duplicate does not establish a
distinct founder.

For K distinct paths the whole panel has K! equivalent orders. A
specified path has one position. Its cost in nats is the negative log
conditional probability plus log((K+1)/(K−1)), the cost of moving from
K−1 to K under the count prior. The search nominates a deletion by the
smallest margin between private sequence support and this cost. Every
sequence in the larger panel competes against a single inherited mosaic
of its peers. A repair can reveal that a previously retained sequence
was itself a crossover. An explicitly introduced sequence pays its
named price. A different comparison asks whether **any** of the K
words could be a shared transmission. Each such proposal leaves
(K−1)! orderings instead of K!, so the combined odds are the mean
of the K individual odds. Replacing this mean with the largest odds
can reject a valid addition simply because it had more opponents.
A count increase also requires a better complete fit. These checks
share the same reads, so the search takes the smallest margin.

The search tries removing a weak continuation. When a simple removal would stop the search,
it can compare an alternative that changes which row to leave out
along the chromosome. The same complete fit prices both explanations.
It then compares replacements of a prefix or suffix and splits into
two continuations. A successful change can expose a new one. Each pass
halves the maximum number of fully scored proposals so that the total
storage for these alternatives is quadratic in the number of paths.
At fixed count K, each refinement start allows up to 2K+3 distinct
full refits across its rounds. That covers one complete set of K suffix
exchanges, K rotations, two local edits and a tract change. Later rounds
share the unused allowance. A recorded stop leaves further arrangements
untested. A rejected proposal does not change the incumbent's evidence.

After a count is revisited, a higher scoring panel at that count must
pass its own comparison with a smaller panel before displacing the
incumbent. Tied and untested explanations can remain unresolved.

After choosing a count K, assembly also considers the scored sets of
K+1 transmitted sequences. A shared inherited sequence can explain
several individuals without establishing another founder. Its status
does not reduce the supported K. The comparison combines the competing
origins of a set before assigning a founder identity. Each individual
contributes once to that set's likelihood. The conditional origin score
measures support and has no interpretation as a calibrated probability.

For origin comparisons the same grouping law applies to the proposed
biological paths. The records keep the underlying fitted scores and
the separate log prior ratios in omitted-row order.

Before assigning identities, test whether an interrupted shared tract
can stay together. Matching stretches must have distinct flanks on both
sides with no complete redraw between them. Shared bin count nominates
a donor for each recipient. The same whole-chromosome likelihood ranks
those changes at fixed frequencies, then evaluates the strongest one
with new frequencies. A tie in donor nomination cannot decide an edit.

Once the K biological rows have competed on content, the last linkage
check can exchange entire tails or rotate several paths together while
preserving the chosen local sequences. A provisional transmission can
still require a content fit before assignment. Both use the same proposal
comparison and score. The origin calculation retains competing sets that
tie after the sharing adjustment. Two arrangements can differ only
by the names used in their local dictionaries. Combining them requires
a consistent bijection in each block, unchanged calls, preserved
allele and orientation uncertainty, and equivalent likelihoods in both
read orders. If that equivalence is unclear, both remain in the comparison.
Untested joins remain visible, even
when the selected path order changes during projection.

A losing arrangement of K paths can still propose a better set of
K+1 transmissions. Inverting one split replaces two transmitted paths
with one joined path. Two such joins on the same K+1 paths therefore
retain at least K−3 whole paths in common. Assembly checks opponents
within this bound and includes their tied scores. This limits the
nominations, not the likelihood of more distant arrangements. The
history records skipped starts. Every nominated set reaches the same
comparison of origins.

A proposed change can come from a single block or a longer tract.
A wider omission without a witness cannot cancel a witnessed allele
elsewhere. An unresolved shared label in the ordinary block comparison
or conflicting supported calls still leads to withholding.

For a winning transmission set, challenge each possible omission.
Let Dᵢ be the private sequence contrast of row i against a mosaic of
its peers. The transmitted copy is present whichever founder supplied
it. Its partner cannot account for both copies. When testing the number
of distinct founders, a genuine loss of a copy can instead mimic a new
sequence. In this test, pool carriers first and give loss at any
particular marker prior odds of 1/L relative to an intact bit, for L
markers in the span. This distributes one unit of prior odds over
the span. It is a nuisance model for marker exposure. It cannot
identify the length or number of physical deletions.
The log support for omission is Sᵢ − Dᵢ, where Sᵢ is the
sharing adjustment of the remaining founders. Normalize the sum over
omissions against the competing origins, including the possibility that
every row is independent. The direct fits of the subsets are recorded
separately. Report all ties in the `origin` event. An `origin tie`
identifies other transmitted sets that remain unresolved.

### Resolving founder connections

A proposed founder can be a patchwork of two others. Conversely,
deleting an extra sequence can leave the correct sequence at each end
of a chromosome but put the ends on the wrong founders. The final
[owner comparison](../haploom/path_transmission.py) acts once on the
full component. Every merge can change the number of founders, transfer
tracts, reconnect sequences and consider a shared transmission.

A short span contributes a proxy to the next mesh. Its job is to
represent the sequences carried by the samples. After projecting a
transmitted set to the selected number of owners, assembly checks
whether exchanging two arms improves that representation. It holds
all local labels and their multiplicities fixed and uses the same
whole-span score as the rest of the intact search. A unique improvement
can change the connections and frequencies in the next mesh. The
`proxy_exchange` flag records it. The next level still scores its own
proposals on the original observations. A recurrent recombinant can
be a useful representative even when its biological origin is unknown.

If a unique omission would replace the incoming founders, compare
the two assignments on that same nominated descendant. A final
one- or two-row edit can instead displace one or two whole sequences.
In either comparison, the [transmission model](../haploom/path_profile.py)
lets each owner set retain all its K founders and explain a displaced
sequence as an inherited mosaic shared by its carriers.

Assembly considers the following connections together.

* Exchange two ends with the frequencies fitted to the incoming
  chromosome. The unchanged flanks still contribute to the score.
* Transfer a shared region and exchange a neighboring arm in one
  proposal. The [donor scan](../haploom/path_donor.py) uses both
  original sequences and counts each bin in the overlap once.
* Revisit the intact sequences in the leading panels before
  coherent reduction. Projection can destroy a useful sequence on a
  poor background. Nominate it in place of its closest current
  sequence, measured by the number of different bin labels. Skip
  tied owners. Repeated nominations have no effect on the score.
* Follow a directed change of ancestry. Sum the posterior number of
  copies making that change between consecutive bins where the two
  founders differ. A common middle sequence can hide the exact cut.
  Join the supported arms and let the other two meet directly or
  through a third founder. The shared sequence can also continue
  to an end. For example, A can continue as B on the right while B
  continues as C from an earlier point. Consider keeping either the
  left or the right pair of identities. Both changes compete as one
  proposed arrangement. A complete redraw breaks the connection.

For a single sample, let F include the left bin, B include the right
bin, and T be the per-copy transition matrix. The directed counts
are proportional to the elementwise product of T with
`Fᵀ T B + F T Bᵀ`. The two terms allow either physical copy to
change. Normalize the table to two copies before adding samples.
Use these counts only to propose sequences.

After ranking the distinct proposals on the complete intact fit,
consider at most K for comparison. Fit the union of both sets for
each nomination. This requires at most K+2 distinct sequences. Under
K independent draws from its frequencies w, the probability of
drawing a particular set of K distinct sequences in any order is
K! times the product of their w values. Compare those products to
prioritize assignments with better representation. The common words
cancel. This search heuristic can miss a rare founder or favor a
prolific parent. Its value contributes no extra likelihood.

For each challenge, pool the carrier evidence for the displaced
sequences with both read orientations and all possible partners
present. Use the marker map to sum over possible donor histories
of each sequence. Use a most likely history to specify the actual
emissions, including switches inside a bin. When two histories
describe the same sequence, represent that sequence once.

Given at most two distinct extra sequences, evaluate all subsets
including the intact panel. Refit the copying frequencies for each.
The comparison gives absence and presence of each nominated
transmission equal prior odds. The prior for founder count and
sharing applies to the K owners. Each included transmission pays
for its donor history once, relative to its rendered emissions.
Average the resulting terms over the distinct subsets, working in
log space. A duplicate can leave fewer choices on one side. These are conditional
scores. Pooling evidence and choosing a sequence for the marker
likelihood approximate integration over an unknown pedigree.

The `owner suggestions` event records search limits. Each `owner
comparison` records its fitted scores and the difference in nats.
The assignment must beat the current set under the common comparison.
Each row can change at most once in this step. Recompute a later
challenge against the revised words. Scores from different alternatives
cannot be added. The transmission class retains its score. A tied
assignment is available to the identity check. When all four possible
connections are well supported, two different pairs of owners can
have nearly equal scores despite very different carrier counts.

The refit uses evidence from outside an omitted interval to predict
carriers, then examines the reads inside it. A proposal can fill withheld
alleles or challenge earlier calls. When both happen, the comparison
also prices fills by themselves. A rejected replacement cannot split an
unchanged row in that comparison.

If replacements span several bins, the comparison can propose a subset.
Keep the fills together. With those fills in place, compute the likelihood
change at each replacement bin from both exterior messages and both read
orders. Jointly propose the bins that do not lose support beyond numerical
tolerance. A complete refit compares this proposal, the original set and
the fills under one objective. A promising local change cannot on its
own overturn a call. Keeping the entire set allows weak changes to support
one another across bins.

For feedback, the initial chromosome paths predict carriers from outside
each held block. These predictions and the reads in the block propose
rows for local selection. Original discovery candidates and the previous
local leaders also compete. The local search refines the leading proposal
and tests one generation of additional sequences from unexplained reads.
These include single rows and pairs missed on both flanks. A new row
can contribute uncertainty to the chromosome even when none of its sites
has enough support for a local call. A proposal supplies no independent evidence
for the target call. Once selection stops, the full chromosome search
compares counts and links on the final set of local rows. See [the comparison](../haploom/path_revision.py) and
[local reselection](../haploom/chromosome.py).

### Marker discordance during feedback

After the first selection, predict each library’s genotype from the
other blocks, excluding the read overlap around the target block.
The prediction uses the selected sequences, shared labels, orientation
uncertainty and local failure probabilities. Compare the observed reads
under this prediction with their likelihood under the cohort background.
A ratio x becomes (1−e)x + e when a fraction e follows the background.

At each site, e is zero or follows an arcsine distribution on [0,1].
Fit the incidence of the second possibility across the component.
[Marker calibration](../haploom/path_calibration.py) integrates over e
and leaves each library’s own likelihood factor out when calculating
its adjustment. The pilot and incidence still use the cohort. This
conditional estimate measures discordance without identifying its
cause. A genuine rare allele can also disagree with an incomplete pilot.

Fit the adjustment once. Any subsequent local selection, count comparison,
phase assignment and refit use that same observation law. The calculation
preserves the original discovery record. The search history reports
incidence, site count and mean and maximum adjustments.

```toml
[assembly]
read_classes = 3
feedback_rounds = 2
```

These are the defaults. The current reader accepts 1, 3, 5, 7 and 9 for
`read_classes`. The value 1 omits the sharing profile. All other accepted
values pass the same estimated profile to the numerical code. They do
not select different numbers of fitted classes in this build.
`feedback_rounds` accepts 0, 1, 2 and `"auto"`. Zero skips selection and
marker calibration. One allows a single selection followed by calibration.
The default and automatic settings allow a second selection under the
fitted law. If neither selection nor the law changes, assembly can finish
feedback early.
The command-line option `--feedback-rounds` can set the choice on a fresh
fit. A continuation keeps the committed choice. To change it, copy
through discovery and start assembly on that copy.

## Checkpoint and recovery

The [store](../haploom/path_store.py) writes one `HLPTH005` record stream
per chromosome under `checkpoints/assembly/<contig key>/assembled`.
A single writer holds the publication claim. The first commit binds the
upstream local result, assembly code identity and scientific settings.
Each completed component has its own commit. Its directory locates the
variable-length component table so status can check the prefix before
reserving memory for the evidence and history. A final commit distinguishes
a completed empty chromosome from an interrupted run.

The writer can discard bytes beyond the last committed frame. Within an
unfinished component it saves progress after a completed feedback round
and after the full panel search. The minimum interval is five minutes.
Set `execution.progress_minutes` or `--progress-minutes` to zero to save at
every eligible boundary. The interval and CPU grant are execution settings.

The two provisional files `assembled.progress` and `assembled.previous`
hold changed local selections by round and, when available, the winner
and its competitors. The writer retires them after committing that
component. On resume it restores the latest usable snapshot, rebuilds
the grids and computes marker calibration from the first round's dictionary.
It warns about damaged snapshots and recomputes the component if neither
survives. Incompatible or damaged committed products still raise an error.

Status reports provisional bytes separately. A copy keeps matching
snapshots still available at transfer time. The assembly receipt records
`feedback_reused`, `panels_reused` and `progress_bytes_written` on a fit.
In `assembly_search.tsv` each selection's `changes` lists the original block
ID and the first difference in the comparison. Reasons are `ties`,
`candidate`, `count`, `calls`, `orientation` and `probability`.
Keep the original workspace until the copy and its status have been checked.

## Interpreting the reports

For included chromosomes the publisher gathers completed products in
included order under `<run>/assembly/`. An explicitly assembled excluded
chromosome has a separate directory under `assembly/excluded/<contig key>/`.
The [report writer](../haploom/path_report.py) uses zero-based retained
indices, inclusive first and last indices and one-based physical positions.
Unavailable numeric fields can be blank in TSV or null in JSON.

| File | Information |
|---|---|
| `assembly_counts.tsv` | Selected count, score and margin in nats, retained alternatives, ties, count ambiguity, omissions, verification, private support and overlapping origin counts |
| `assembly_reselections.tsv` | Final local rows, original matches, call counts and the scored local candidate and row |
| `assembly_search.tsv` | Ordered decisions and rejected proposals, with operation-specific details in JSON |
| `assembly_segments.tsv` | Released segment limits, source components, founder counts and called or withheld cells |
| `assembly_breaks.tsv` | Retained indices and positions of continuity cuts |
| `assembly_identity_flags.tsv` | Founder and first position of an identity annotation within a component |
| `assembly_alternatives.json` | Retained competitors with their scores, frequencies and paths |
| `assembly_summary.json` | Format, per-contig summaries, totals, origin bits, conventions and archive filenames |
| `assembly_haplotypes_<hash>.npz` | Per-contig component and segment arrays, selected row data for reselected blocks, and identity annotations |

Paths index the final local dictionary. Use the original discovery selection
for blocks without a reselection record. A row correspondence of −1 means
there is no unique earlier match. A call of −1 is withheld. The origin bits
distinguish local support, external witnesses, refits, fills, replacements
and splits. Flags can overlap. Latent rows alone cannot justify release.

The value in `component_i_alt_probability` describes the ALT allele
conditional on the selected local sequence or the refitted path. Read
it alongside `calls`, `withheld` and `origin`. A high value can support
the allele on a segment even if the segment is attached to the wrong
founder. For example, a value of 0.999 gives no assurance that this row
belongs to the same biological founder at both ends of the chromosome.
Inspect `assembly_breaks.tsv`, `assembly_identity_flags.tsv` and the
retained alternatives when following a row across a join. An unobserved
parent can pass one recombinant sequence to many offspring. Those reads
may identify the sequence accurately while leaving its origin unresolved.

For each changed block, `rows.release` holds the actual local decision,
including the revised carrier counts and mass, unseen sites, witness
and agreement masks, per-sample depth and unknown slots, expected
unknown copies, alternative panels, search limits and margins in nats.
The archive uses `component_i_block_b_selection_` for these local fields.
The consensus uses candidate zero's rows. When phase or count is tied,
the chromosome can score another leader with a different number of rows.
Use `rows.release.search.candidates[rows.leader].panel[rows.order]` to
recover the scored sequences in chromosome order. The report gives the
same indices in `leader` and `candidate_row`. The number of agreeing
carriers for a consensus row cannot establish a unique mapping to another
leader. A sample without depth retains two unknown slots and contributes
no exposure. The search records the evaluated candidates and omissions.
An unbounded margin can occur when no other candidate was evaluated.

A proposal rejected as an independent founder may still help explain
a transmitted mosaic. Keep it in the nomination history. Only a
comparison on the chosen assignment's score scale can dispute its
alleles. Recording the same nomination again cannot introduce a new
conflict or resolve one.

For K greater than one, `private_margin_nats` reports the minimum
over rows after subtracting each row's own sequence cost from its
evidence against a shared mosaic of the others. The comparison specifies which sequence
is being challenged. The full unordered set retains its separate
permutation factor. `private_conflicts` counts rows below
that cost outside numerical tolerance. Both fields are blank when there
is no donor comparison. A true founder can share nearly all its material
with other founders. These conflicts flag rows to examine and do not
on their own reduce K or resolve ties in the fitted objective.

The `private support` event records each row's contrast and cost,
the largest individual fraction of its absolute allele support and
the minimum of the row-specific contrast-to-cost ratios. For fitted count comparisons, `total_gain` is the score for
the larger roster minus the smaller. `omission_range` is the range of
that gain after removing each sample's log likelihood difference in
turn. `weight_sd` is its standard deviation under Dirichlet weights
with one unit per sample and fixed total weight. Both hold the fitted
paths, weights and variational correction fixed. Neither accounts for
family dependence, refitting or the private mosaic comparison. They
describe sensitivity and give no posterior probability for K.

Compare paths only within the scope of a supported identity. A repeated
slot number across segments is insufficient evidence of continuity.
Search scores are conditional on the recorded model and alternatives.
A higher-scoring competitor can fail a sequence evidence check. Read
the final decision together with the margin, count ambiguity and omitted
alternatives. A zero omission count does not certify exhaustive search.

## Known-truth evaluation

```sh
bin/haploom run docs/examples/simulator.toml --output sim-asm --stop-after assembly --cores 2 --memory-limit 2GiB
bin/haploom evaluate sim-asm --output sim-scores --stages assembly assembly_released --cores 2 --memory-limit 2GiB
```

The two explicit stages compare component paths and released segments
respectively. Both need completed assembly checkpoints for the requested
chromosomes. With `--stages available`, the evaluator scores each
chromosome at its latest complete stage. For example, if only y has
completed assembly, it scores selected local panels on x and component
assembly on y. The `all` choice includes initial and selected panels for
each chromosome and adds component assembly wherever complete. Request
`assembly_released` explicitly for evaluation across the release cuts.

In `summary.json`, `stages_by_contig` records the products scored on each
chromosome. The `stages` list gives their union in pipeline order. Each
stage total uses only the chromosomes scored at that stage. Compare
methods on the same set of chromosomes.
