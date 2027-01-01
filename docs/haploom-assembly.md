# Chromosome assembly in the development build

**Founder count.** The development target is reliable inference through
20 distinct founder haplotypes. The search can return a larger panel.
Treat results above 20 as exploratory. Even within the supported range,
poorly represented or indistinguishable founders may remain unresolved.
An estimated count below 21 does not prove that a cross had at most 20
founder haplotypes. Inspect carrier support and unresolved joins as well.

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
The copying likelihood uses the conditional ALT probabilities and
orientation groups of the selected local rows. Within one sample and
site it integrates the uncertain alleles, group orientations and at
most one named-row redraw. With failure probability φ and R local
rows each row has a φ/R chance of being redrawn. The two copies of
a repeated row share its allele and redraw. Splitting a local row
changes R for that partition. Both resulting rows can still have
a common orientation.

This is a per-sample projection. The path score multiplies those
integrated likelihoods over samples. A single uncertain founder
allele shared by several carriers would require multiplying their
conditional likelihoods **before** averaging over the allele. The
difference can affect which join wins. For instance, two carriers
with opposing observations can each be explained by a different
value of one uncertain allele. The shared target-site refit below
pools their evidence conditional on paths. It cannot undo an earlier
choice of paths.

For a proposed set of K founder paths, the [forward calculation](../haploom/path_sum.py)
sums the probabilities of the possible ordered diploid histories for
each sample. A history includes both parental copies and the latent
read orientation. With a distance d in Morgans, a copy redraws with
probability 1 − exp(−2d). The factor two is a working scale of two
meioses for an F2 homologue. A redraw can select the same path. This
model does not estimate a generation label or a crossover rate.

The representative read role links consecutive observed sites.
Unobserved sites pass the role through. This first-order model can
lose phase information from separated mates. For example, an
independent read between the mates may give zero overlap on both
adjacent edges even if the outer observations can share a fragment.
One uninterrupted long molecule does not have this gap.

A complete panel comparison adds the sample log likelihoods, a frequency
adjustment and the log prior for the unordered paths, including shared
dictionary labels. Its founder count term is −log(K(K+1)). The prior
1/(K(K+1)) equals 1/K − 1/(K+1), so it sums to one over positive counts
and does not single out a particular cross size. The frequency adjustment
uses Jeffreys' prior for the categorical redraw distribution, giving half
a count to each named path. Its use with expected draw counts gives a
variational bound for this per-sample model. The fit sums over
histories conditional on fitted frequencies. It does not integrate
jointly over shared founder uncertainty, frequencies, panels and
pedigrees.

Each panel starts with equal named frequencies, regardless of which
search proposed it. Let Z(f) be the likelihood of all observations on
the fitted span for frequencies f conditional on a named draw.
In log odds relative to any one path, the transformation to frequencies
has Jacobian determinant ∏ᵢ fᵢ. With the same Jeffreys prior the log
posterior density in these coordinates is, up to a constant,

    M(f) = log Z(f) + ½ Σᵢ log fᵢ.

At fixed f, sum the posterior expected starts and redraws into each
named path, including redraws of the same label. Write d for those
counts. A library without observations on this span integrates to one
and contributes no draws. A partially observed library retains the
whole span. The EM update normalizes d + ½. A bounded secant step can
accelerate it while preserving ascent of M. The fit stops when the
Euclidean distance from f to the unaccelerated update is at most
10⁻⁶ or after 16 sweeps. The search and count records give the number
of likelihood evaluations in `sweeps` and whether the last met the
tolerance in `converged`. An exhausted fit remains unverified.

Only this last evaluated state supplies the copying frequencies and
sample likelihoods. To compare panels, hold this history distribution
fixed and apply Jensen's inequality before integrating over frequencies.
For αᵢ = ½ and the multivariate beta function B, the resulting lower
bound on the log marginal likelihood is

    log Z(f) + log B(α+d) − log B(α) − Σᵢ dᵢ log fᵢ.

This bound can decrease as M increases. Choosing an earlier iterate for
its bound could select frequencies that have yet to converge. Even a
stationary fit need not be a global optimum. Symmetric data can support
different frequency modes, and the fitted vector cannot describe all
their uncertainty. Interpret it as a conditional point estimate.

### Refitting a founder allele

The [site calculation](../haploom/path_refit.py) conditions on the
assembled paths and removes the target interval from the flanks. A
sample contributes one likelihood averaged over its possible pairs
of carriers. For a vector of founder bits x this is

    Qₙ(x) = Σₐᵦ qₙ(a,b) Lₙ(xₐ+xᵦ).

Here q is the flanking distribution of the two ordered copies and L
is the likelihood for the observed dosage. Aliases share a bit.
An unexplained copy uses the background allele frequency. Two
unexplained copies use the full background dosage distribution.
Each distinct bit starts with equal prior odds. The reported
marginal sums the product of the Q terms over the other bits.

For K distinct bits, the work allowance for one observation is
K³ times the number of bits needed to represent K, with room for
at least two assignments. If every word fits, its ALT count follows
from the word itself. The implementation sums every assignment,
reusing the same carrier weights across consecutive markers. The
weights inside a subset, between the subset and its complement,
and on a single named copy are positive sums. These supply the six
dosage contributions without subtracting nearly equal totals.

When the full table would exceed the allowance, the same likelihood
is evaluated by retaining the total number of ALT bits and the bits
still needed by later observations. The part of each carrier law
common to every owner pair of a given kind depends only on the total.
These kinds are a self pair, two distinct owners, and an owner with
one unexplained copy. Take the minimum mass across each kind. The
remaining carrier weights are nonnegative. Sum across totals, keeping
two labels together while an observation needs their joint state.
Ordered evaluation is a computational device. The likelihood uses all
the observations once. Keep a complete tied group of interactions
together when choosing which dependencies fit.

If all residual dependencies fit, this procedure is exact for the
given flanks. Otherwise, for a particular observation and total, let
M be its average likelihood with no retained bit fixed. Each set of
retained bits contributes its conditional likelihood divided by M.
Multiply these ratios by M once. Sets within an observation are
disjoint. Sets in different observations may overlap. In particular,
two competing explanations of a shared segment still have to agree
on each retained founder bit. Unrepresented dependencies can bias
the marginals in either direction.

The averages for omitted dependencies use pair messages. The
calculation removes the target sample's projected contribution in
one update. Loops can retain indirect evidence from that sample.
The message iteration is bounded and can end before convergence.
The messages guide these averages without adding a second observation
to the final likelihood. A confident marginal remains conditional on
the chosen founder paths and does not establish global identity.

### Origins shared by several offspring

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
A library can span more children than the mesh can join. The final fit
still uses the original map, including every zero-distance interval.
Assembly marks unresolved boundaries as breaks in the released identities.

For identity, use the final fitted paths. A library can connect bins
only where some simultaneous permutation of the named paths changes
its evidence. For each read order, compare entries within four groups.
These are equal named slots, distinct named slots and each order
of one named and one unexplained copy. Omit the latter two when the
unexplained mass is zero. Distinct slots can use the same local row.
An unphased heterozygote can distinguish equal from different slots
without distinguishing the two orders of a pair.

If all entries within each group agree, the library cannot orient this
bin. This check takes at most quadratic work in the number of paths
per library and bin. It detects full permutation symmetry. A library
can still be indifferent to some exchanges. Competing fits and the
balanced identity probes remain necessary.

A chain of different libraries can supply a connection.
A full redraw starts a new graph. A flat bin has no direction of its
own. A library can link both ends across a variable middle whose libraries
see neither end. Permuting that middle as a unit leaves the balanced
likelihood unchanged, even when exchanging just one end loses support.
In this case keep the fitted paths and local alleles, and mark both
boundaries of the disconnected middle. In a `separate spans` event,
`incidence` lists the two limiting cuts and the first bin of each adjacent
evidence group, all zero-based. The same group can recur beyond an
intervening group. Membership permits a link but does not prove identity.

The [mesh](../haploom/path_mesh.py) uses the likelihood at each child's
genetic midpoint, retaining its markers and the two possible read
orders. It estimates links along chains at different spacings.
Both search directions initially keep up to 32 histories per endpoint.
This is the number of histories competing to reach a local name, not
an estimate or ceiling on the number of founders. A heavily reused name
can receive more space as the search widens. Overlapping links nominate
sequences only.

The carrier proposal merges balanced groups in physical order. For
an odd number of children the right group receives the extra child.
A local carrier association supplies a starting point only. Reflecting
the marker order can change this starting point and, in ambiguous cases,
the final count. The score of an initial arrangement alone does not
measure how well its descendants will assemble. The search is finite
and can lose a valid alternative before the final comparison.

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
exchanges, K rotations, two local edits and a tract change. Distinct
equal-pressure tracts share the same slots. To bound search work, their
number must fit K and their total length, including repeated overlap,
must fit one pass over the bins. An oversized tied class is skipped
together and counts as one omitted class. Later rounds share the unused
allowance. A recorded stop leaves further arrangements
untested. A rejected proposal does not change the incumbent's evidence.

To rank a permutation of paths across a junction, split the ordinary
redraw into two equal half-steps. For redraw probability r the half-step
has retention `sqrt(1−r)`, so two steps recover the original transition.
At their meeting point, give a named connection i→j weight proportional
to `sqrt(p_i p_j)`. Normalize all named contributions to their former
total mass and leave the unexplained mass fixed. Each copy crosses
independently. Reversing the chromosome and inverting the permutation
gives the same contrast. A full redraw supplies no linkage information.

Equal named weights give the exact fixed-weight permutation. Unequal
weights can change a nomination even with only one informative flank,
because the midpoint weights can differ from the fit. The contrast
ranks proposals only. The complete candidate faces the ordinary
chromosome score and refit, and the identity probe uses equal weights.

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

A proposed change can come from an individual block or from several
disjoint tracts. The same directional loss that nominates a path change
pairs each entry with its strongest later exit and each exit with its
strongest earlier entry in that library. We expand conflicting edges
to whole discovery blocks. This shortlist can miss a competing pair
when both its ends prefer stronger partners elsewhere.

We maximize the sum of the proposed pressures with an intact block
between tracts. Multiple nominations for one interval contribute only
their maximum. Only intervals common to every best partition enter a
single additional omission sweep. Each target retains its own guarded
exterior. The original chromosome fit prices the combined proposal.
First resolve the allele direction across the best whole-panel fits.
If those fits disagree, withhold it. A shared local sequence cannot
confirm itself when its own conditional evidence loses. A broader
omission can still establish the bit if the individual founder has
replicated carrier support for that direction. Pooling indistinguishable
copies cannot give an individual founder this support. A lone
heterozygote can change partner when a whole tract is hidden, so it
cannot resolve a disputed assignment on its own. A wider omission
without a witness cannot cancel a witnessed allele elsewhere.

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

For m transmitted words, the log support for omitting word i is
Rᵢ − Dᵢ. The refund Rᵢ removes that entire word from the independent
path and count prior. It restores the cost of its dictionary starts,
stays and switches, and includes log((m+1)/(m−1)) − log m because the
remaining m−1 owners have (m−1)! orders. Add the sharing adjustment
of the remaining owners relative to the incoming panel. The result
can be negative. The origin event reports this total in
`omission_refunds` and its sharing term in `sharing_log_ratios`.
For the class, add log(Σᵢ exp(Rᵢ − Dᵢ) / (1 + Σᵢ exp(−Dᵢ))) to the
transmission fit. The denominator includes the possibility that every
row is independent. The direct fits of the subsets are recorded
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
of each sequence. A most likely history specifies the physical
emissions, including switches inside a bin. Two histories can tie
while spelling different words. For instance, two unoriented
alleles with the same marginal probability can carry opposite
bits when paired with a known partner.

Average the signed likelihoods of distinct co-optimal words. Weight
each by the conditional mass of all donor histories spelling that
word, normalized over the retained family. Each score already
corrects for the corresponding conditional emissions. This is an
approximation to integrating every possible physical sequence.
The history records the number and score range of those renderings.
In the diagnostic count comparison, preserve available labels
before grouping and report conflicts across the resulting range.

A backward maximum certifies which distinct prefixes can still
attain the best score. Visit their continuations depth first and
group aliases before pricing a word. The shadow and the initial
assignment allow `bit_length(K)²` complete renderings per side
for K donors. In the final owner search, A nominations share
`2 A bit_length(K)²` rendering scores. Reserve one on each side
of every later offer. Check both complete families before fitting
either. Rejected and superseded scores count against the same total.
Each score fits at most three nonempty subsets of displaced roles.

If the complete comparison ties or exceeds the remaining allowance,
leave its rows unresolved and continue on independent rows. Within
a sampling tie keep the intact-fit ranking. Overlapping proposals
with the same priority cannot win by their position in the list.
A later accepted edit invalidates even a disjoint comparison.
Rebuild deferred rivals once on the
final words, check their nomination again and use only the remaining
allowance. This verification challenges release without opening
a second editing pass. A stronger or tied rival can dispute a link
or call. Unpriced rivals have no numerical gap and also participate
in disagreement checks.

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

A tied assignment gets its own conditional allele comparison before
release. Keep the original biological score and count decision. Compare
the resulting allele and source row together at each affected marker.
A shared row can separate into two supported parts without identifying
their connection, even inside one bin. An identity flag or segment break
can therefore occur inside a bin without changing the map or inferring
a crossover. A disagreement about the allele itself withholds that call.
A disagreement in one interval does not remove support in a second
interval when every allowed alternative retains enough copies of the
same physical path carrying that second allele.

Only distinct final ties participate. Earlier nominations and rejected
counts cannot veto an allele. For a tied transmission, condition on its
emitted copies once. Check the smallest retained multiplicity of each
word over all allowed omissions. This preserves an unchanged row while
allowing any disputed owner to challenge a connection.

For feedback, the initial chromosome paths predict carriers from outside
each held block. These predictions and the reads in the block propose
rows for local selection. Original discovery candidates and the previous
local leaders also compete. The observation view gives a technical copy
no additional witness. Local reselection keeps the chromosome's fractional
library weights. The chromosome-wide model still needs separate validation
for partially shared measurements. The local search refines the leading proposal
and tests one generation of additional sequences from unexplained reads.
These include single rows and pairs missed on both flanks. A new row
can contribute uncertainty to the chromosome even when none of its sites
has enough support for a local call. A proposal supplies no independent evidence
for the target call. Once selection stops, the full chromosome search
compares counts and links on the final set of local rows. See [the comparison](../haploom/path_revision.py) and
[local reselection](../haploom/chromosome.py).

### Marker discordance during feedback

After the first selection, compare two predictions of each library’s
reads at one marker. Both use the same pilot paths, local rows,
orientation uncertainty and row failure probabilities. For M, use the
copy probabilities inferred from outside the block and its read guard.
For M₀, draw both copies independently from the pilot frequencies,
including the unexplained mass. Both predictions average over read
order and include the ordinary cohort outlier probability.

With probability e the marker loses the link to its flanks, giving
likelihood (1−e)M + eM₀. The [calibration](../haploom/path_calibration.py)
uses M/M₀ as its clean factor. If the exterior changes only which
aliases predict an identical dosage distribution, this factor is one,
even when the reads disagree with the dictionary.

At a site e is zero or has an arcsine distribution on [0,1]. Fit the
incidence of the latter across the chromosome component. Each factor
is raised to the library’s measurement weight. Calculate the posterior
mean u of e leaving out the recipient’s entire measurement group at
the site. The pilot and fitted incidence still depend on that group.
An uninformative
library can inherit a nonzero u from other observations. This conditional
model measures discordance. It cannot identify the cause or distinguish
a real rare allele absent from the pilot from a disrupted link.

For cohort likelihood Q, write a = M₀/Q. The coefficient used by the
existing cohort-centered observation channel is r = u a/(1−u+u a).
Indeed, for either read order and genotype likelihood L, dividing
(1−u)L + uM₀ by Q(1−u+u a) gives (1−r)L/Q + r. This common scale
cancels across candidates evaluated on the same pilot and marker set.
The recipient’s reads enter the normalization through a. The history
summarizes the applied coefficient r, set to zero on missing cells.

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
feedback early. Checkpoint identity uses the effective setting. The linked
spellings share one key, and automatic feedback binds to two rounds.
The command-line option `--feedback-rounds` can set the choice on a fresh
fit. A continuation keeps the committed choice. To change it, copy
through discovery and start assembly on that copy.

## Work sharing

The node budget covers chromosomes, joins, sample batches and temporary
storage together. During feedback, wide blocks can use shared sample
lanes. Shorter searches can run on separate interpreter workers while
there are enough blocks and memory. Both placements use the same
local selection. A blocked chromosome writer waits outside the active
fit. Work on unrelated chromosomes can continue.

Independent joins in the same level run concurrently. A worker mapping
covers its connected component, including intervening retained sites.
The saved marker indices remain relative to the full chromosome.
Sibling jobs can lend idle cores to a surviving join. A single final
join can still split work over samples. Each new proposal depends on
the outcome of the earlier comparison, so a grant of 76 cores need
not yield 76 continuously active cores.

## Checkpoint and recovery

The [store](../haploom/path_store.py) writes one `HLPTH006` record stream
per chromosome under `checkpoints/assembly/<contig key>/assembled`.
A single writer holds the publication claim. The first commit binds the
upstream local result, assembly code identity and scientific settings.
Each completed component has its own commit. Earlier stages keep their
own records. Resuming assembly can reuse them without writing another
copy of the observations or the original local panels. Its directory locates the
variable-length component table so status can check the prefix before
reserving memory for the evidence and history. A final commit distinguishes
a completed empty chromosome from an interrupted run.

The writer can discard bytes beyond the last committed frame. Within an
unfinished component it can save after each feedback round, each
nonterminal level, the first complete search start at the root and the
final panel search. By default saves are at least five minutes apart.
When a wider allocation is needed, the writer first saves any completed
level or root start that would otherwise be lost.
Set `execution.progress_minutes` or `--progress-minutes` to zero to save at
every eligible boundary. The interval and CPU grant are execution settings.

The two provisional files `assembled.progress` and `assembled.previous`
hold changes to local selection by round. An intermediate save retains
the latest children, tied families, first-level words and search history.
A completed root start also preserves the settled panels and ordered
competitors, with one copy of shared paths. A completed search replaces
that state with the winner and its competitors. No pair-likelihood grids
are stored. The writer retires both snapshots after committing that
component. On resume it restores the latest usable snapshot, rebuilds
the grids and computes marker calibration from the first round's dictionary.
It warns about damaged snapshots and recomputes the component if neither
survives. Incompatible or damaged committed products still raise an error.

Status reports provisional bytes separately. A copy keeps matching
snapshots still available at transfer time. The assembly receipt records
`feedback_reused`, `levels_reused`, `root_start_reused`,
`panels_reused` and `progress_bytes_written`. Level diagnostics use
`boundary_updates` keyed by the original cut. Apply changed rows before
each level, then retire cuts strictly inside each completed batch.
In `assembly_search.tsv` each selection's `changes` lists the original block
ID and the first difference in the comparison. Reasons are `ties`,
`candidate`, `count`, `calls`, `orientation` and `probability`.
Keep the original workspace until the copy and its status have been checked.

After relatedness has finished, a command with `--contigs` checks the
joint binding and the requested chromosomes. The same call publishes
their reports. It leaves other chromosomes' tables alone. Run
`bin/haploom report STUDY --output TABLES` once to gather the available
products in input order. Add `--stage assembly` to require every selected
assembly. Omit `--contigs` on an assembly invocation to finish the included
chromosomes and publish the run's combined results. Rerunning a command
repairs its own report and reuses the completed fits.

## Interpreting the reports

The complete included set uses `<run>/assembly/`. A strict subset
uses `<run>/results/<selection key>/assembly/`, with its own adjacent
`ties/`. Read the `output` field of each assembly entry. Two writers
of one selection share a publication lock. Disjoint selections can
finish in either order. An explicitly assembled excluded chromosome
has a separate directory under `assembly/excluded/<contig key>/`.
The [report writer](../haploom/path_report.py) uses zero-based retained
indices, inclusive first and last indices and one-based physical positions.
Unavailable numeric fields can be blank in TSV or null in JSON.

| File | Information |
|---|---|
| `assembly_counts.tsv` | Selected count, score and margin in nats, retained alternatives, ties, count ambiguity, convergence, sweeps, omissions, verification, private support and overlapping origin counts |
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

`omissions` counts skipped nominations plus stopped searches on the final
component, once per attempt. A stop can leave several nominations untested.
A later sweep can skip the same nomination again. The search table separates
`skipped_by_operation` from `stops_by_reason`. The latter sums to `search_stops`
for the component. The batch with `terminal=true` summarizes work already
in the final history. Only earlier joins contribute to `child_omissions`.
Their count conflicts and frequency fits describe local proposals.

`verified` means the selected panel's frequencies converged and the final
search recorded no omissions. Even a well-supported panel can fail this
strict check when a split screen limits refits. `unresolved` also covers a
count conflict, an identity flag or a wholly unissued row. Inspect those
separately. `untested_row_cuts` counts distinct pending founder and boundary
pairs on the selected panel. Neither search effort nor convergence measures
statistical confidence. The revision event's `best_fit` describes the fresh
frequency fit with the highest revision score, including the source option.
Ties, carrier checks and masking still govern the released calls.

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
