# Founder allele refit

Refit uses the painting's decoded labels and their posterior masses to reconsider individual founder alleles with untempered site evidence. Labels are held fixed: this is not another ancestry search. N is scoring samples, L sites and K founder rows. Tied incompatible updates release unknown alleles. Pedigree does read this output: its preparation uses the [reference decode](pedigree.md#reference-projection), a repaint on the refitted panels, so a refit change to a founder allele can change the trajectory classes the pedigree sees. The pedigree returns nothing to the refit.

The sections below identify semantic units, not separately configurable pipeline steps. [Outputs](../user/outputs.md), [record contracts](../reference/records.md) and [costs](../developer/costs.md) describe their public boundaries.

<a id="fr01"></a>
## fr01 Refit scoring set and founder-pair table (posterior carriers expanded to sites, founder view, untempered robust logs)

Expand the painting's decoded labels onto sites and form untempered genotype evidence from the founder view under the [shared observation model](observation.md), using the painting's outlier and allele-misread rates. Score the posterior carriers ([fr08](#fr08)), each carrier cell at its held-out pair mass. Sites with no scoring sample retain their alleles; painting’s tempered bin objective is not reused as the site objective.

Implementation: [science/refit/refit.py](../../haplotype_reconstruction/science/refit/refit.py), [science/painting/release.py](../../haplotype_reconstruction/science/painting/release.py).

Parameters by name: `REFIT_TIE_QUANTUM`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="fr02"></a>
## fr02 Refit coordinate ascent: flip and two-row phases, rounds, interaction, sweeps, class penalties

Within each site, run the named sweep schedule with flip rounds before two-row rounds. Rank qualified moves, withhold conflicting tied alternatives, otherwise apply independent moves and rescore affected candidates. Limit each row’s changes as declared. For finite tables, score a two-row move by the identity `joint_gain = flip_gain(a) + flip_gain(b) + Delta_ab`, where `Delta_ab` is the pair curvature. Cached single-row gains make each pair score O(1). A table containing a $-\infty$ entry (a zero likelihood at robustness epsilon 0; input genotype likelihoods must be finite and non-negative so log entries lie in $[-\infty, +\infty)$) uses an O(1) `(finite_sum, ninf_count)` accumulator (tracking the finite sum alongside the count of $-\infty$ terms) for gains and conflict checks, preserving finite swap gains without evaluating infinity minus infinity. A move is eligible when its gain, net of signed class penalties, exceeds the tie quantum: a departure from the painted allele pays the penalty of its carrier class, a return regains it, and a two-row move sums its cells. After the sweeps and fills, every cell the refit decides (a called cell with a class prior, or a fill) is released only when its allele's posterior log odds against the other (the class prior for the painted call, flat for a fill, plus the carriers' reads) reach the [release log odds](release.md); all such decisions are taken on the same final allele column, then the failing cells are released unknown together; a failing called cell is counted with the ambiguous alleles, and a failing fill stays unknown. A called cell with one scoring carrier is scored but not identified (with one carrier a wrong allele and a sample that does not carry the row are the same observation): its call is local selection's, released at that stage's search level (0.85 with two supporters), not at the budget, so the refit publishes it unknown and withholds it from the inference panel as well: the repaint and the family phase, which read that panel, see a missing allele there ([fr06](#fr06)). A called cell with no scoring carrier keeps its upstream call; the export withholds it unless a painted carrier observes it. Every count here (the carrier class, the favouring supporters, the fill supporters) is the expected count of carriers, each counted by its posterior mass of the row ([fr08](#fr08)), rounded to the nearest integer: one sure carrier and one of mass 0.3 are one carrier, two of mass 0.75 are two, and carriers of mass 1 give the integer counts. Moves are ordered by their penalised gain. Every departure needs at least `min_supporters` own-row carriers favouring it (in a joint flip a carrier shared by both rows counts for both cells; in a swap for neither); a fill of an unknown allele uses a flat prior and the same support count. A per-site certificate counts the eligible moves left, those refused for support and those eligible after the fills.


Implementation: [science/refit/refit.py](../../haplotype_reconstruction/science/refit/refit.py).

Parameters by name: `min_supporters`, `coordinate_sweeps`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(K^2); O(P); O(n). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="fr03"></a>
## fr03 Refit tie classes and decision order (carrier-scaled quanta, wide classes, convention)

Sort exact gains stably, form carrier-scaled tie components and identify wide classes. Stable comparison sorting is bounded by `STABLE_SORT_COMPARISON_LIMIT` keys (depth at most 12); larger arrays use eight fixed-width radix passes over IEEE bit images. Depth-first labelling of at most 2(n − 1) interval-relation edges forms the same tie partition. Counting placement gives content order inside classes. Ordinary classes use the row/pair convention; wide classes retain value order as distinct choices. Reversal changes order within allowed classes, never their membership.

Implementation: [science/refit/refit.py](../../haplotype_reconstruction/science/refit/refit.py).

Parameters by name: `REFIT_TIE_QUANTUM`, `REFIT_TIE_QUANTUM_PER_CARRIER`, `WIDE_CLASS_QUANTA`, `STABLE_SORT_COMPARISON_LIMIT`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(n). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="fr04"></a>
## fr04 Refit ambiguity release (tied mutually exclusive moves released unknown)

For mutually interacting moves in one tie class, apply each hypothetically and test whether the other still qualifies. Mark every conflicting pair in one pass and release all involved alleles as unknown before rescoring. A called allele withheld by this ambiguity cannot be filled later in the site.

For finite tables, the conflict test uses O(1) gain updates: after a move flipping rows V, another move's gain changes by the sum of its pair curvatures with V. Two candidates sharing a row exclude each other because applying either invalidates the other's move kind; mark their endpoints directly.

In the single-row flip phase, every tie class with at least two members is examined before any flip is applied, and all marked rows are released together. In the two-row phase, conflict checking is top-tie-class-first (C_1-first): let C_1 be the highest-ranked tie class. When C_1 has at least two members, only C_1 is examined for conflicts: let T contain the endpoints of C_1's members (all called and unswapped in the current two-row round). For each v in T, take `m_T(v) = min(0, min_{u in T, u != v} Delta_vu)`. Candidate i with endpoints a,b is certified when `gain_i + 2(m_T(a) + m_T(b))` passes both the positive-gain and minimum-gain gates. For disjoint members i,j, their cross-curvature sum W is at least each member's bound. Two certified members therefore cannot conflict; every other relevant pair remains examined. Shared-row marks always apply. If any conflict is found in C_1, all marked rows are released together and the round is re-scored without applying any two-row move; otherwise non-interacting members of C_1 are applied. When C_1 is a singleton, the leading prefix of untouched singleton classes is applied in decision order, stopping before the first multi-member class so an unambiguous higher-gain move is not blocked by a lower-gain tie (which is re-scored next round). This C_1-first two-row rule preserves 0/1 REF/ALT swap equivariance and agrees with all-class checking whenever no higher-gain singleton is coupled to a lower-gain conflicting tie class. An independent serial reference in the test suite retains direct gains and exhaustive conflict tests.

The identities and certificate preserve the mathematical rule. Floating-point threshold or tie decisions can differ from direct sums at rounding-level equalities. A conservative gain allowance is `2 (2K + 20)^2 eps_machine max(1, max|table|)` nats (twice this for comparisons of two gains). Witnesses pin the accepted production decisions and record the direct-reference margin where they differ.

With S coordinate sweeps, work per site is `O(N + (S + 1) K^3 log K)` for both finite tables and tables containing $-\infty$ entries. Each single-row flip sweep takes at most O(K) rounds of O(K^2) work. In each two-row round, base scoring and stable mergesort ordering of up to O(K^2) candidates cost O(K^2 log K), and checking C_1 uses O(1) curvature updates (with certified-pair pruning on finite tables) or O(1) `(finite_sum, ninf_count)` updates when $-\infty$ entries occur. Unshared members of C_1 form a matching of size at most K / 2, and rows in shared-row conflicts are released unknown permanently, so conflict checks cost at most O(K^3) per sweep and amortize to O(K^3) across releasing rounds, while at most O(K) two-row rounds run per sweep (tight at O(K^3 log K) per sweep).

Implementation: [science/refit/refit.py](../../haplotype_reconstruction/science/refit/refit.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(N + (S + 1) K^3 log K) per site for both finite tables and tables containing -infinity entries (at most O(K^3 log K) per two-row sweep; shared-row conflict checks amortize to O(K^3) across releasing rounds). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="fr05"></a>
## fr05 Refit fill rule for alleles the painted panel left unknown

After the coordinate sweeps, visit alleles that were already unknown in the painted panel. Test the declared allele order, the class penalty and the supporter gate. The fill's prior is flat (with the cohort allele frequency as its prior, wrong fills exceeded the flat prior's on development replays). Preserve unknown on insufficient evidence; this fill cannot undo ambiguity withholding of an originally called allele.

Implementation: [science/refit/refit.py](../../haplotype_reconstruction/science/refit/refit.py).

Parameters by name: `min_supporters`, `REFIT_TIE_QUANTUM`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(K^2). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="fr07"></a>
## fr07 The run's class penalties (start-state gain histograms, pooled coefficients)

Before any move, each contig records the histogram of its start-state single-flip gains by carrier class (one carrier,
2, 3-4, 5-8, 9-16, 17-32, 33 or more, of the expected carrier counts of [fr02](#fr02); one carrier never departs), each
gain the refit's own: the posterior carriers' cells mixed by their pair masses ([fr08](#fr08)). The run's histograms are summed (integer counts, any
order). Zero gains use an exact zero bin, preserving their neutral likelihood contribution. Nonzero gains use the symmetric signed bin midpoints. Fit each identifiable carrier class separately, with discounted borrowing from nearby classes and a fixed conservative pseudocount. The mixture score and borrowing ignore neutral gains. The lower bound on the coefficient uses all scored cells across the run and equals 0.5 divided by the larger of 4,096 and the run total. The upper bound is one half. The prior penalty is the log odds of concordance and interpolates between finite class anchors in log carrier count. The coefficient is a working penalty parameter. One coefficient per class and run (4.21 A7: the arm frozen by gate G7', ADVICE2 16.2; per contig
the estimates were unstable on TroMau's halves). The histograms score cells under the observation law at the run's site
allele-loss rates ([fr09](#fr09)), so they follow the run's allele-loss fit: the histograms, the priors and every contig's
moves run in the run-wide pedigree step.

Implementation: [science/refit/refit.py](../../haplotype_reconstruction/science/refit/refit.py),
[science/refit/run.py](../../haplotype_reconstruction/science/refit/run.py),
[stages/refit/tasks.py](../../haplotype_reconstruction/stages/refit/tasks.py).

Parameters by name: `CARRIER_CLASS_EDGES`, `MINIMUM_CLASS_CELLS`, `GAIN_BIN_WIDTH`, `GAIN_LIMIT`. Values, units and current
rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(cells) per contig for the histogram; O(classes x bins) for the pooled fit.

<a id="fr08"></a>
## fr08 Posterior carriers and their held-out masses (the label's probability with the focal site removed)

The carriers are posterior, not gated (4.36): a sample enters the table at a site when both tracks of the painting's
decoded pair path at the site's bin are singleton anchored classes (founder rows), whatever the pair's posterior; no
release gate. Each carrier cell carries three masses, from the painting's stored top pair masses
(`ComponentPainting.pair_masses`): w, the posterior mass of the decoded class pair, and for each track its row mass, the
summed mass of the stored pairs that contain the track's class. The remainder `1 - sum` of the stored masses carries no
row (it holds the other pairs and the panel-error states, which emit as BACKGROUND), so it enters every mass as 'not a
carrier'; a decoded pair outside the stored pairs has w = 0. All three are held out at the site on the
genotype-likelihood route and full-data masses on the read-state route (below). The row masses enter only the counts
([fr02](#fr02): the expected carriers, rounded); w enters the cell likelihood, which is
scored as `(1 - delta) P' + delta B` with `delta = 1 - w`, P' the refit's mixed likelihoods and B the cohort
likelihood ([shared observation model](observation.md)): a wrong label explains the cell by a cohort draw, so the
cell's outlier weight is `1 - (1 - eps)(1 - delta)`. Using the full-data posterior instead would let a cell that
supports the old panel raise its own weight (the design review's item 9: a cavity probability .85 becomes .915 after
the focal read).

On the genotype-likelihood route (`read_classes = 1`) w is a fixed-model GL division with a top-four remainder
approximation, computed without another decode. The painting's bin emission is a product of per-site factors
`e_j(pair)`: the site's floored probability of its mixed likelihoods under the pair's genotype law (two copies of one
class share one allele), raised to `1 / D`, where `D = 1 + max(n_w - 1, 0) * r` is the bin's design effect at the
release chain's strength (`PaintingTransitions.site_correlation`), accumulating informative-site counts `n_w` over the
explicit parent reference windows declared by `PaintingBins.window_index` (`science/refit/weights.py`). Holding the chain, its copying model and the design effects fixed,
`gamma_b^-j(pair) = [gamma_b(pair) / e_j(pair)] / sum_s gamma_b(s) / e_j(s)`. The painting product keeps the
`PAIR_MASS_TOP` = 4 largest faithful unordered pair masses of each sample and bin (`ComponentPainting.pair_masses`,
[pr12](painting.md#pr12)); they are divided by their own factors, and the remainder `1 - sum` by the factor of the
unexplained-copy pair (BACKGROUND, BACKGROUND), the cohort ALT frequency's prediction. That double-BACKGROUND remainder
is a proxy for a mixture of states: it holds the other pairs and every panel-error state, and a one-track panel error
emits as (BACKGROUND, named). The refit recomputes the factors
from the painting's states, the raw genotype likelihoods of every sample and the painting's emission law (the
calibration's held-out reference law, its outlier rate and allele misread). A unit test checks the division against
a decode without the focal site; on b_famhsd chr1 decoded on this route with the stored copying model, explicit
single-site cavity decodes (below) at fixed design effects agreed with the division to a mean absolute error of 1.6e-5
to 1.8e-5 in the released pair's mass, where the hold-out itself moved it by 3.2e-4 on average (correlation of the two
shifts about 0.99).

On the read-state route (`read_classes > 1`, every standing design and TroMau) w is the full-data read-state carrier
weight: the stored full-data mass of the released pair, not a held-out mass. There the chain emits from read classes
and the genotype-likelihood factor is not the site's factor. Explicit single-site cavity decodes measured the
difference: one selected site hidden in every 25th bin (3 offsets), for all samples at once (that site's read counts
zeroed and its genotype-likelihood row flat), the fine painting decoded again with the run's stored copying models and
label-continuity outcome (4.33 runs b_famhsd chr1, 92,866 carrier cells per masking mode, and b_adq chr1, 45,346).
Against the cavity mass the full-data mass shifted by a mean absolute 5.4e-6 to 6.8e-5 with design effects fixed (the
same with them recomputed), the largest single shift 0.064. The genotype-likelihood division had 3 to 6.5 times that
mean error there, of the cavity's sign in only 14 to 28 % of the cells that moved by more than 1e-4. On either route a
carrier site the painting does not read (outside the selected sites) or an unobserved one keeps the stored masses of
its bin; a decoded pair outside the stored pairs has w = 0. Memory: the read-state route adds a peak of
about 154 MB on TroMau chr7; the genotype-likelihood route at most the grid plus one `WEIGHT_BLOCK_BYTES` block (1.21 GB
on chr7).

Why posterior carriers and expected counts (4.36). The 0.9 release gate both dropped informative carriers below it
and counted every carrier above it as certain, though released pairs in [0.9, 0.99) are wrong 4.75 % of the time
(lab436 f_paint). Taking the decoded pair everywhere with integer counts released 1,873 more unknowns over 30 replayed
designs: a soft carrier lifted a lone carrier's cell to class 1 or supplied the second supporter, and the cell then
failed the release odds. Counting each carrier by its row mass removes that: replays of the 30 saved 4.35 runs with
truth (lab436 p_refit; refit with expected counts and class priors refitted on the same carriers, against the 4.35
refit) gave founder allele errors 98,158 → 98,180 and missing 146,054 → 146,087, released unknowns 16,426 → 16,532,
changes right / wrong 7,839 / 1,991 → 7,828 / 1,999 and fills 9,850 / 476 → 9,925 / 474. The class priors ([fr07](#fr07))
score the same weighted cells and expected-count classes as the moves. Earlier (4.33-4.35) the carriers were the
released singleton pairs and the priors scored unweighted cells; replays of 4.33 runs (b_famhsd chr1 and chr2, b_adq chr1,
b_sr003 c1 and c2; gate and priors fixed; all read-state): flips right / wrong 83 / 80 → 81 / 60, fills right / wrong
134 / 13 → 134 / 10, right calls withheld 718 → 733, wrong calls withheld 218 → 219. The gain is the weighting itself
(the class A carriers of b_famhsd chr1: wrong flips 18 → 0).

Implementation: [science/refit/weights.py](../../haplotype_reconstruction/science/refit/weights.py),
[science/refit/run.py](../../haplotype_reconstruction/science/refit/run.py),
[stages/refit/tasks.py](../../haplotype_reconstruction/stages/refit/tasks.py).

Parameters by name: `PAIR_MASS_TOP`, `WEIGHT_BLOCK_BYTES`. Values, units and current rationale are in the [generated
parameter reference](../reference/parameters.md).

Cost and scope: O(N L) per component for the stored masses; on the genotype-likelihood route O(N L_s P) more for the
factors (P stored pairs), the painting's mixed likelihoods at the selected sites built in sample blocks of at most
`WEIGHT_BLOCK_BYTES`.

<a id="fr09"></a>
## fr09 Site allele-loss rates after the painting (posterior carriers, deployed read law, site mixture over both allele directions)

The [observation law's allele-loss channel](observation.md#ob02) needs each site's signed rate $m_j$ (ALT loss or REF
loss); it is estimated once the painting has found the copying structure, and read by the refit and every later stage.
Every class of the estimator runs in both allele directions, the two directions sharing one share and one rate law, so
the estimate is equivariant under swapping REF and ALT: the swapped data give the same sites and rates with the
directions exchanged (a unit test checks the estimator, the channel and the refit cell). Only the painting's selected
marker columns are rated (the sites it reads, where it predicts the latent dosages the redraw law needs); every other
panel column keeps $m_j = 0$, and nothing beyond the painting's edges is rated.

**Carriers, posterior (4.36).** A site's carriers are the refit's posterior carriers ([fr08](#fr08)) at the painting's
selected sites: every sample whose decoded pair at the site's bin names two founder rows, each cell weighted by w, the
pair's mass held out at the site (on the genotype-likelihood route; the full-data mass on the read-state route, where
fr08 measured it within a mean 6.8e-5 of the single-site cavity mass). Every class's cell law is
`w lambda + (1 - w) B`, B the cohort draw under the same class law (below): what a doubtful carrier says about the
site's founder alleles is discounted by its mass (otherwise its reads count as a cohort draw, which still carries the
class's allele loss), and a carrier of mass 1 is scored by its own law alone; cells with w = 0 are not scored. There is no gate at the release level, which counted every carrier above it fully.

**Cell laws under the deployed read model.** Each carrier cell is scored on its REF/ALT counts under the library read
model the evidence stage fitted and made the genotype likelihoods with (per library hom error $e$, heterozygote ALT
mean $h$, the heterozygote's beta-binomial inverse concentration), so the ordinary class's cell likelihood is the
deployed $L$ up to a per-cell constant common to every class (a unit test checks the ordinary and both loss classes
against the evidence stage's own likelihood kernel and the channel, cell by cell). The painting's misread $d$ (symmetric
in the two alleles) and outlier redraw $\epsilon$ against the latent cohort law apply as in the refit. The site classes,
each graded class in both allele directions:

- ordinary: the deployed law $\lambda$;
- allele loss at rate $m$: the observation law's channel of $\lambda$, ALT loss or REF loss, the lost branch being the
  read model's own law of the surviving allele's homozygote (not a point mass), with $f = 0$;
- conversion at rate $c$: one allele's reads read as the other in every genotype; REF to ALT ($e \to e + (1-e)c$ at
  hom-REF, $h \to h + (1-h)c$, a hom-ALT cell's REF mean $e \to e(1-c)$) or its mirror image ALT to REF;
- site misfit at rate $d'$: a site-specific redraw against the cohort law, $(1-d')\lambda(g) + d'\sum_{g'}q(g')
  \lambda(g')$, which explains carriers without the allele and non-carriers with it alike (direction-free);
- balance shift $b$: the heterozygote's ALT mean is the site's $b$ (an ALT deficit) or $1 - b$ (a REF deficit) instead
  of the library's $h$ (partial allele bias).

For every class, direction and rate the site's founder alleles (all rows, binary) are refitted by coordinate ascent to
convergence (single-row flips, each flip taken when it strictly raises the profile; guard `MISS_ALLELE_SWEEPS`, every
replayed design converges in at most 6 sweeps), from the painted panel's alleles; an uncalled one starts at the site's
majority allele under the latent cohort law, the sign of $\sum_n (P_n(2) - P_n(0))$, so the start does not depend on
the labels (swapping REF and ALT negates the sum term by term), and at an exactly balanced site both complementary
starts are searched and the better profile kept (the two starts exchange under the swap; a single start broke
equivariance there, Sol review C).
Grids, one per class for both directions, all at uniform step 0.1 on model-derived identifiability half-spaces:
conversion `MISS_CONVERSION_GRID` on $(0, 1/2]$ (0.1 to 0.5: minority read conversion; above $1/2$ allele identity
flips and aliases loss); site misfit `MISS_MISFIT_GRID` on $(0, 1/2]$ (0.1 to 0.5: founder genotype stays the majority
branch, $1 - d' \ge 1/2$; on whole-space grids $d' > 1/2$ accounted for all 156 true hard sites lost across the five
simulated loss designs); balance shift `MISS_BALANCE_GRID` on $(0, 1/2)$ (0.1 to 0.4, mirror 0.6 to 0.9: above
near-complete silencing where depth-1 heterozygotes are unidentifiable from loss); and allele loss `MISS_RATE_GRID` on
the complementary half-space $[1/2, 1)$ (0.5 to 0.9: at least half of heterozygotes lose the allele, keeping its
heterozygote mean $(1 - m)/2 \le 1/4$ strictly inside the balance-contested region so mild allelic imbalance never
leaks into loss, and $m < 1$ so the lost allele retains observable evidence). Interior grid refinement (halving the
step to 0.05 on the same intervals) changes 0 decisions on b2_tc2, TroMau, b_bc8 and b_famhsd and 1 on b_tc and
b_d3p_f0, with no collapse on 2x depth designs, while pushing the largest share fits over 1 minute (67 to 99 s vs 3 to
21 s at step 0.1).

**The run's mixture.** Fit all loss, conversion, misfit and balance rates jointly across
scored sites. Each rate has its own share. Corresponding ALT and REF loss rates share a
group, as do the two directions of each conversion and balance rate. Each group divides its
mass equally among its members. The class likelihood therefore averages over rates using
their fitted masses. The group shares maximise the log
likelihood $\ell(x) = \sum_s \log \sum_g W_{sg} x_g$ over the simplex of the share groups ($W_{sg}$ the group's mean
component likelihood at site $s$), a concave maximisation (the mixture-weight maximum likelihood; Koenker and Mizera
2014). A simplex EM reaches it only slowly where shares are small: on b_bc8 it stopped at its 20,000-update guard in
each historical single-rate fit with shares still moving (over an hour at 32 threads). It is solved by a primal log-barrier path:
maximise $\ell(x) + \mu \sum_g \log x_g$ (strictly concave, so each maximiser is unique and independent of the start)
by Newton steps on the group shares under $\sum_g x_g = 1$, one parallel fixed-chunk pass over the sites per step for
$\ell$, its gradient and its Hessian, with a backtracking line search inside the simplex (a step whose increase is
below the objective's floating-point resolution taken in full); each centre exact (the Newton step moves no share in
floating point), then $\mu / 10$, from $\mu = S / G$ and `MISS_SHARE_START`, until the barrier's duality gap $G\mu$
is at the objective's floating-point resolution ($\epsilon_{\text{machine}} \max(1, |\ell|)$): the result is a
finite-barrier solution, the maximiser to that resolution, with no tolerance of its own. The EM's own rule is then
asserted (a plain EM update from the shares moves no share by more than `MISS_SHARE_TOLERANCE`), and the simplex KKT
gap ($\max_g \partial_g \ell - x \cdot \nabla \ell$ per site) and whether the `MISS_SHARE_ITERATIONS` step guard was
reached are recorded. Groups the data cannot tell apart (a flat optimal face) follow the barrier maximisers to the
face's analytic centre (identical groups get equal shares): the tie rule, deterministic. A first version stopped at
the first centre meeting the EM rule, which can sit far from the maximiser along nearly flat directions (Sol review
C's fixture, 1,000 sites at relative likelihoods $(1, 1 + 10^{-10})$: $(0.5, 0.5)$ against the maximum $(0, 1)$; the
barrier now ends at $(9 \times 10^{-7}, 1)$). The line-search constants and the factor 10 shape the path only.

The loss weight for one direction sums the site's component weights over all rates in that
direction. These are empirical weights on profile likelihoods, which use the same reads to
fit the founder alleles. For the deployed rate, normalise just the components of that direction
and take their mean rate. Equivalently, a rate contributes in proportion to its fitted share
times the likelihood of the site's data under that rate. ALT loss has positive sign and REF
loss has negative sign. The reported run-wide mean uses the fitted shares of both directions.

Scale the site's rate by a smoothstep of the direction weight from zero at 0.5 to one at
`RELEASE_POSTERIOR`. The high-confidence site counts still use `RELEASE_POSTERIOR`.
Only one direction or class can have weight above 0.5. For conversion and misfit,
`gated_site_classes` applies the same ramp to the component weights of the chosen class
and assigns the remaining mass to ordinary. Balance shifts leave the site untouched.
The sparse overrides are stored in `founder_refit/miss_fit` (`class_sites`, `class_weights`).
The refit, reference decode and family phase form sparse likelihoods only at gated sites
(`site_class_likelihoods`). The misfit redraw uses the fine painting's genotype predictions
for other samples where available and the evidence fallback elsewhere. Repaint loads those
predictions even when no donor is named. Conversion alone does not need them. QC-A corrected
rows keep their replacement likelihoods. All other rows use a shared per-cell log scale
that respects REF and ALT exchange. The foreign-read model in repaint and family phase
also needs the probability of replacing one read. Two additional ratios per sample
and gated site (16 bytes) use separate log scales for the two homozygotes so a
small likelihood relative to the best genotype cannot erase the ratio.
Pedigree preparation reuses the selected-marker support
established during the corrected reference decode. The run's record (`founder_refit/miss_fit`) holds
the mean loss rate, the class and component shares, per-class and per-direction site counts and each contig's active sites with their
signed rates, loss weights and sparse gated class sites/weights; the refit's histogram and moves, and every later stage,
read it (their identities bind it), and the report writes `founder_refit/site_miss.csv` (with the lost allele) and
`site_miss_fit.csv`.

With the carrier weights ([fr08](#fr08)) the refit's carrier cell is `w P'_m + (1 - w) B_m`: the mixed likelihoods and
the redraw on L_m at the site's rate, as every refit cell; the weight w is the painting's label posterior with the
focal site removed, whose division removes the factor the first painting multiplied in, computed at m = 0 (the
painting reads no allele-loss rate), so w is computed from the raw likelihoods and does not depend on the site's rate (the
site is held out). On the read-state route w is the stored full-data mass and reads no likelihood.

Validation (replays of saved 4.33 runs with the leave-one-site-out carriers, uniform half-space grids and converged
sweeps, carrier weights 1 so that the rates' effect is isolated; at $m = 0$ the refit equals the stored refit on every
component of every replayed run). Equivariance: a unit test checks the estimator (profile tables, shares, weights,
signed rates), the channel and its read-class factors, the refit cell and the founder search's start (including an
exactly balanced cohort) under swapping REF and ALT; at full scale the allele-swapped inputs of b_tc, b_f3c, b_famhsc,
b2_k16b and b_d3p_f0 give the same hard sites and rates with the directions exchanged (largest profile difference
9e-13 nats). With the alternatives as mixtures over their grids, the 11x short-read loss designs b_tc, b2_tc2 and b_f3c
call 486 / 2, 498 / 0 and 379 / 0 hard sites (true / false; recall 80.9, 77.7 and 80.3 %), b_famhsc calls 474 / 0
(70.4 %) and the 2x designs b2_k16b 80 / 0 (27.3 %) and p5_k24 92 / 0 (32.1 %); a per-site maximum over the grids on
the earlier fold route called 477 / 2, 465 / 1, 342 / 0, 223 / 0 and 6 / 0 on the first five. The refit's ALT error on
the hard sites' founder cells called in common falls from 42.0, 50.7, 38.4, 26.6, 19.0 and 19.0 % (4.33) to 8.1, 9.3,
5.4, 6.4, 14.0 and 12.4 %. Recall is bounded by the deployed law: the symmetric misread lets a REF founder explain the
few heterozygous carriers that keep their ALT reads at 2d per cell, and at 2x a lost heterozygote and a shifted allele
balance give nearly the same counts. The controls without simulated loss call few sites: b_d3p_f0 7 (2 ALT, 5 REF;
5 refit cells change, down from 18 on the fold route), b_famhsd 5 (5 ALT, 0 REF; 6 refit cells change) and b_bc8 none.
TroMau calls 16 sites (13 ALT, 3 REF; rates 0.5 and 0.6); 7 refit cells change. The barrier share fit reaches the
convex maximum on every replay (KKT gap $\le 10^{-14}$, never hitting the Newton-step guard) and agrees with plain EM
wherever EM converged (all but b_bc8, where EM stopped at its 20,000-update guard after 1 h 51 min at 32 threads). A
cheaper screen (flank carriers, then held-out decodes only for sites that could reach the gate) was tried and dropped:
hiding a dense window of candidates wholesale in one decode called 224 TroMau sites through one region the fold and
leave-one-site-out designs do not call, and bounding each decode to the observation fit's share of a window took as
many decodes as the folds on every realistic contig.

Implementation: [science/refit/miss.py](../../haplotype_reconstruction/science/refit/miss.py),
[science/refit/weights.py](../../haplotype_reconstruction/science/refit/weights.py),
[stages/refit/tasks.py](../../haplotype_reconstruction/stages/refit/tasks.py),
[stages/refit/records.py](../../haplotype_reconstruction/stages/refit/records.py).

Parameters by name: `MISS_RATE_GRID`, `MISS_CONVERSION_GRID`, `MISS_MISFIT_GRID`, `MISS_BALANCE_GRID`,
`MISS_ALLELE_SWEEPS`, `MISS_COUNT_TABLE_DEPTH`, `MISS_SHARE_START`, `MISS_SHARE_TOLERANCE`, `MISS_SHARE_ITERATIONS`,
`MISS_SHARE_CHUNK`, `MISS_LOG_FLOOR`, `MISS_SITE_TILE`, `HOMOZYGOTE_MISS_FACTOR`, `RELEASE_POSTERIOR`. Values, units and
current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: the carrier masses as in [fr08](#fr08) (the painting's leave-one-site-out pass, still run, costs per
candidate cell the bound O(rows x classes) and per exact cell the within-bin walks O(sites in the bin x classes^2) per
track pair processed, 0.02 to 0.73 % of the run's CPU on 10 replayed designs, 0.43 % on TroMau); then O((1 + G) x sweeps x scored cells) per site over the ordinary law and
the 33 class-direction rates, parallel over sites; the share fit O(sites x G^2) per Newton step over the 16 share
groups, about 135 to 155 steps at the chosen $m_1$ (all five $m_1$ at 32 threads: b_bc8 2.36 M sites 20.7 s, b_famhsd
2.36 M sites 20.0 s, TroMau 2.00 M sites 15.7 s, smaller designs 3.2 to 9.4 s).

<a id="fr10"></a>
## fr10 Per-founder read-yield channel and loss-only refit (simultaneous full-K Quasi-Poisson EM, multi-scale depth windows, ordered yield likelihoods)

Haplotype-local deletions and sequence divergence depress read alignment on a single founder haplotype without affecting other founders carrying the same allele. A heterozygous carrier of a depressed founder $x$ and an intact founder $y$ therefore yields biased allele counts rather than a balanced heterozygote, causing discovery and unordered refits to mis-call the depressed founder's allele. The read-yield channel estimates each founder's relative read yield $\rho_{f,s} \in [0, 1]$ from total read depth alone ($\text{DP}_{n,s} = \text{REF}_{n,s} + \text{ALT}_{n,s}$) and the painting's released singleton founder labels, so its detection and yield estimates are bit-identical under swapping REF and ALT.

**Simultaneous full-K Quasi-Poisson EM and omnibus F-test.** Excluding founder-QC-excluded libraries and QC-A contamination-flagged libraries, each sample's expected depth at site $s$ scales as $\mu_n r_s$ ($\mu_n$ the sample's contig mean depth floored at `YIELD_DEPTH_FLOOR`, $r_s$ the non-excluded total depth at $s$ divided by $\sum_{n \in \text{keep}} \mu_n$). For each physical window half-width in `YIELD_WINDOWS_BP`, exact integer prefix sums aggregate sample depth $O_{n,s}$ and expected exposure $E_{n,s}$ across markers within the window in $O(N L)$ time. At each site, simultaneous $K$-founder Poisson EM (`YIELD_EM_ITERS` iterations) fits the unpenalized MLE rates strictly linearly in $O(N \cdot \text{iters} + K)$ per site with no small-$K$ caps, and evaluates the Gamma-regularized rates (pseudo-count `YIELD_PRIOR_ALPHA` around the null rate) lazily on F-test-passing sites only. On het-only complete deletions with haploid exposure $H$, the symmetric $\operatorname{Gamma}(1, 1)$ prior produces an $O(1/\sqrt{H})$ fixed-point shrinkage ($\approx 1/\sqrt{H + 1}$ rather than $1/(H + 1)$); `YIELD_EM_ITERS = 14` and `YIELD_PRIOR_ALPHA = 1.0` are kept because loosening them degrades low-depth specificity without improving high-depth recall. An $O(N \alpha(K) + K)$ Parity Union-Find over active-founder carrier edges ($H_f > 10^{-9}$, excluding edges touching inactive founders whose total incident exposure is $\le 2 \times 10^{-9}$ reads so ultra-low-exposure samples cannot spuriously anchor or bridge active bipartite pairs) counts unanchored bipartite connected components $n_{\text{bip}}$ to compute the effective design-matrix rank $\operatorname{rank}(X_{\text{obs}}) = K_{\text{active}} - n_{\text{bip}}$, setting exact degrees of freedom $\text{df}_1 = \operatorname{rank}(X_{\text{obs}}) - 1$ and $\text{df}_2 = N_{\text{valid}} - \operatorname{rank}(X_{\text{obs}})$ (skipping sites with $\operatorname{rank} < 2$ or $N_{\text{valid}} \le \operatorname{rank}$). Exact across-sample residual Pearson dispersion $\phi_{\text{resid}} = \max(1, \chi^2 / \text{df}_2)$ self-calibrates for read-length and paired-end correlation across markers in the window, and the omnibus Quasi-Poisson statistic $F = (D / \text{df}_1) / \phi_{\text{resid}}$ is tested at the Bonferroni-adjusted per-window level `YIELD_F_ALPHA` divided by the number of windows. When multiple windows pass, the window with the smallest $p$-value (earliest window on exact ties) supplies the site's yield vector. Active-site yields are normalized by the permutation-invariant `YIELD_REF_QUANTILE` quantile of founders with haploid exposure above `YIELD_MIN_EXPOSURE` (capped by the inverse window relative cohort depth so copy-number gains cannot pull intact founders below the loss threshold), clipped to [`YIELD_RHO_FLOOR`, `YIELD_RHO_CEILING`], and loss-clamped to $\rho^{\text{loss}}_{f,s} = \min(\rho^{\text{eff}}_{f,s}, 1)$ (while uncarried/low-exposure founders with haploid exposure $\le$ `YIELD_MIN_EXPOSURE` and unanchored bipartite components of size $\ge 2$, where only the pair sums are identifiable under the bipartite gauge shift, keep $\rho^{\text{loss}}_{f,s} = 1$) so only identifiable well-exposed depressed founders tilt heterozygote read balance. Active component-panel column indices (`yield_sites`) and loss-clamped yields (`yield_rho`) excluding [fr09](#fr09) gated `site_miss` sites are persisted sparsely on `ComponentRefit` for downstream consumers; per-move provenance (`move_source`, setting `gain_nats = NaN` for FR10-decided moves and counting `yield_changed_alleles` and `yield_reversed_alleles` separately from primary `median_changed_gain_nats`) is recorded on `ComponentRefit` and `RefitSummary`.

**Ordered read-yield likelihoods and loss-only refit.** For an ordered carrier pair $(x, y)$ with unequal yields ($|\rho_x - \rho_y| >$ `YIELD_DIFF_TOLERANCE`), inverting the deployed library read model's pre-error allele balance $(b_{\text{ALT}}, b_{\text{REF}})$ gives ordered heterozygote read fractions $w_{10} = \rho_x b_{\text{ALT}} / (\rho_x b_{\text{ALT}} + \rho_y b_{\text{REF}})$ and $w_{01} = \rho_y b_{\text{ALT}} / (\rho_y b_{\text{ALT}} + \rho_x b_{\text{REF}})$, matching the deployed heterozygote mean identically when $\rho_x = \rho_y$. The normalized four-state likelihoods $(g_{00}, g_{01}, g_{10}, g_{11})$ omit the cancelling binomial coefficient, hoist per-sample and per-site depth terms, and pass through the ordered allele-misread and cohort-redraw observation law (floored at `YIELD_LOG_FLOOR` before taking logarithms). On F-test-active sites that are not already gated by [fr09](#fr09) (`site_miss` loss, conversion, or misfit), the loss-only refit re-evaluates only depressed founders ($\rho <$ `YIELD_LOSS_THRESHOLD`) that have observed carriers at the focal site by steepest-gain single-row coordinate ascent (withholding and freezing tied interacting moves that share an observed carrier, while applying non-interacting tied moves together; preserving upstream calls for 0-carrier depressed founders; a depressed founder with one carrier cannot reach the supporter count and is released unknown in both panels) against `RELEASE_LOG_ODDS` and rounded posterior-mass expected supporter counts ($\ge$ `min_supporters`, counting carriers whose per-sample evidence exceeds `REFIT_TIE_QUANTUM`, consistent with [fr02](#fr02) and [fr08](#fr08)), keeping every intact founder fixed at its primary refit alleles in both the released and inference panels.

Implementation: [science/shared/yield_loss.py](../../haplotype_reconstruction/science/shared/yield_loss.py), [science/refit/yield_loss.py](../../haplotype_reconstruction/science/refit/yield_loss.py), [science/refit/run.py](../../haplotype_reconstruction/science/refit/run.py), [contracts/refit.py](../../haplotype_reconstruction/contracts/refit.py), [stages/refit/tasks.py](../../haplotype_reconstruction/stages/refit/tasks.py), [stages/refit/records.py](../../haplotype_reconstruction/stages/refit/records.py).

Parameters by name: `YIELD_WINDOWS_BP`, `YIELD_F_ALPHA`, `YIELD_LOSS_THRESHOLD`, `YIELD_EM_ITERS`, `YIELD_PRIOR_ALPHA`, `YIELD_RHO_FLOOR`, `YIELD_RHO_CEILING`, `YIELD_REF_QUANTILE`, `YIELD_MIN_EXPOSURE`, `YIELD_DEPTH_FLOOR`, `YIELD_REFIT_SWEEPS`, `YIELD_DIFF_TOLERANCE`, `YIELD_LOG_FLOOR`, `REFIT_TIE_QUANTUM`, `RELEASE_LOG_ODDS`, `min_supporters`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: $O(|W| N L)$ for prefix-sum windows and $O(|W| L (N \cdot \text{YIELD\_EM\_ITERS} + K))$ for simultaneous full-$K$ EM; loss-only refit runs only on the sparse active sites $A \ll L$ with a depressed founder ($O(A N)$) and persists $O(K A)$ sparse yields per component.

**Allelic dropout and paralog withholding (M-B16).** The single-founder dropout gate fits the dropout rate over the fixed grid to one row's carriers. The pooled gate combines rows above the site contribution floor with at least one rounded supporter. If a sample carries two different contributing rows, split its pair mass equally over their fitted log likelihood ratios. Apply the carrier threshold to that mean once and round total supporter mass once after pooling. This is a composite score for competing single-row explanations. It prevents a single aberrant library from supplying two supporters but can reduce sensitivity to concurrent errors on two overlapping founders. The copy-gain and paralog tests remain separate.

<a id="fr06"></a>
## fr06 Refit stage, product, records and downstream reach

Publish refit component panels and diagnostics under evidence/painting/parameter identities. Each component keeps two panels: the published calls (evaluation, export and reports read them) and the inference panel (the published alleles at kept sites, missing elsewhere). Withholding a one-carrier call removes it from both. Repaint and family phase read the inference panel. The inference-change total includes changes to or from missing. M-B16 artefact withholding has its own move source and is excluded from the FR10 totals. Resume only compatible records. Evaluation reads the original refit axes; export consumes the separate release/withholding view. Pedigree preparation reads the repaint on these refitted panels (the compact record `painting/refit_reference`), not the painting made before the refit.

Implementation: [stages/refit/tasks.py](../../haplotype_reconstruction/stages/refit/tasks.py), [science/refit/run.py](../../haplotype_reconstruction/science/refit/run.py), [stages/refit/records.py](../../haplotype_reconstruction/stages/refit/records.py), [contracts/refit.py](../../haplotype_reconstruction/contracts/refit.py).

Parameters by name: `SITE_TILE`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: Per-contig evidence and painting inputs, label expansion and O(K L) refit/gain arrays.
