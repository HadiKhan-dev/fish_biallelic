# Founder refinement mechanisms

The complete semantic-unit descriptions are in [refinement](./refinement.md).

## acceptance

See [RS08](./refinement.md#rs08) for the model, decision order, parameters and limits.

## best of two

See [RS12](./refinement.md#rs12) for the model, decision order, parameters and limits.

## checkpoints

See [RC07](./refinement.md#rc07) for the model, decision order, parameters and limits.

## count continuation

See [RC17](./refinement.md#rc17) for the model, decision order, parameters and limits.

## count pass

See [RC09](./refinement.md#rc09) for the model, decision order, parameters and limits.

## diplotype exchange

A founder row is a path through the prepared rows of its blocks, so refinement can only choose among the splits of
a diplotype that some block already holds. When every carrier of a haplotype carries it with the same partner, a
block's genotype data fix the carriers' diplotype but not its split into two rows; the other split is then built
here, on each component of the final assembly after its last refinement fit, and accepted by the refinement's own
exact objective.

Decision order, per component with at least three founders:

1. Every sample's maximum path under the objective is painted over unordered founder pairs.
2. Row v is locked to u on a maximal run of sites where every sample whose path uses v is in the state {u, v},
   u != v; the samples using v anywhere in the run are its carriers. Each such run is also offered extended: the
   maximal interval containing it on which some carrier uses v and every carrier using v is in {u, v}, with the
   same carriers (samples outside the carriers are not read).
3. An anchor is a founder w (not u, not v) that a sample using v at an end of the run pairs with v at the
   neighbouring site outside it; an extended run also keeps its strict run's anchors. Every anchor gives one
   candidate; an extended candidate equal to an earlier one is dropped.
4. The exchange row X, on the run's objective sites: X = v where u = v, X = 1 - w where u != v, uncalled where a
   needed call is missing. Where u != v the pair {w, X} has the dosage of {u, v}; where u = v != w it is one dose
   off and the objective charges it. No allele is estimated from evidence.
5. Copies are left out: a candidate whose X has no called disagreement with one of the K founder rows on the
   run's objective sites (the row v itself and rows other than the partner included; an uncalled allele agrees
   with anything) would put no new called allele content into the panel and is never scored.
6. Score every non-copy candidate on every sample. The whole-cohort gain must exceed the fixed-K acceptance
   quantum q = 2^-9 nats, both with all samples and after removing the most-gaining sample. The trial must also
   pass both carrier-support comparisons below. Commit the largest passing whole-cohort gain, breaking ties by
   v, start, stop and w in ascending order. Repaint and derive the candidates again after every commitment.
7. After a pass with commitments the component gets the ordinary fixed-K fit of its level, with the polish when
   the run has one, on the panels that now hold the exchange rows; if the fit changes the panel the pass runs
   again. An equal-F family of the old panel is replaced by the family of that fit.

Let d_s be the change in sample s's maximum-path objective across the component, and C the carriers on the
current panel. Credit positive gains only from C and debit losses from every sample. The resulting score is
S = sum over C of d_s + sum outside C of min(0, d_s). An exchange requires both of the following.

- S must exceed log(2 (L−1) K (K−2)) + q, where L is the number of marker positions scanned and K is the number
  of founder rows. Given the current painting, an edit can be named by a boundary, its inside direction, row v
  and the rank of the anchor among founders other than v and its inside partner. The inside partner and the
  maximal locked run follow from the painting. The logarithm is the cost of choosing one such descriptor with
  uniform weights and equal starting weights for an edit and for keeping the panel. With extended runs (below) a
  descriptor names a strict run or its extension, so a complete code would add at most log 2 = 0.69 nats; the
  cost leaves it out, and no decision measured on the benchmark lies within that margin.
- S − max(0, max over C of d_s) must exceed q. This allows any one carrier's entire improvement to reflect its
  private path. A genuine change seen in a single carrier can consequently be withheld.

Why extended runs. A lock is defined over every sample whose path uses v, so one sample outside the carriers that
takes v with another partner, often by a near tie of its maximum path, ends the strict run there, and the move over
the whole stretch is never offered. The extended run is built from the carriers alone and is offered beside the
strict run. It changes the search, not the acceptance: the exact objective still charges that sample's loss in full,
and only the carriers supply positive evidence (S above). On 188 simulated contigs of 17 designs, replaying the
pass on saved inputs with and without extended runs, the outcome changed on two contigs, each by one extra
commitment that lowered the founder allele errors (one-to-one called-allele mismatches against the true founders:
10,848 to 6,861 and 1,577 to 1,545); on the other 186 the commitments and panels were identical.

The first comparison charges the search on the fitted painting. The second checks whether evidence remains in
other carriers. The objective uses clipped genotype likelihoods and maximum paths, so neither comparison provides
a calibrated probability of phase error. Accepted records include the carrier-backed gain, its deletion residual,
the descriptor cost and L.

A committed X is one appended prepared row in each block of its run: the source row on all four published arrays
outside the run's sites, X inside (probability the allele, 0.5 where uncalled, no supporter). Outside the run an
uncalled allele of the appended row is the same latent allele as the source row's, so the objective's
unknown-allele classes there are unchanged. The final product's record keeps the appended rows (panel, source row,
site range, alleles) in commitment order; the completion's own record keeps its panels.

Limits. The leave-one-out condition is a support safeguard, not an identifiability rule: the candidate and its
carriers are derived from all samples. The move cannot supply an allele that no row holds, reaches only runs with
a third row to anchor on, and leaves the part of an excursion outside the locked run. The objective can prefer a
split that is not the true one. Cost per round: one painting, O(S L K^2), and one exact score of the whole
component per candidate, with at most K - 2 anchors per run (min(K - 2, 2S) for a strict run), at most K runs
per site and at most one extended run per run (165 scored candidates became 857 on the 188 contigs above); rounds
are one per commitment
plus one. A block holds at most 32,766 prepared rows (the int16 code of uncalled alleles): trial
panels are built in batches within it and a commitment beyond it is an error.

## site exchange

Discovery can leave two recombinant rows in one block. A panel assembled from whole prepared rows then has the
two founders' tails exchanged from a site inside that block, and samples that carry a founder straight through pay
a switch there. Site exchange gives the objective F a way to fit those tails. It runs after the diplotype exchange
when a component has at least two founders and at least two objective sites (`offers_site_exchange`).

For founder rows a < b and a component site t, the trial keeps both paths before t and exchanges them from t on.
For an interior cut, append two literal splices to the containing block. Each takes its own prepared row before
the cut and the other founder's prepared row from the cut to the block end. Both splices read the rows present
before the move. They copy released and inference calls, ALT probabilities, support and the latent owner IDs of
uncalled alleles. Completion fills, released calls at sites outside the objective and shared unknown alleles
therefore follow the donor. The final product records the source and donor row IDs and the splice range in append
order. In later blocks the paths swap prepared rows. A cut at a block boundary swaps paths starting with that
block and adds zero rows.

The exchange record uses schema 5.

Price all founder pairs on a symmetric Morgan-capped coarse grid (`site_exchange_coarse_grid`): cuts march
symmetrically inward from both ends of the objective sites so every step between consecutive coarse cuts (and at
both tails) spans at most `SITE_EXCHANGE_MAX_COARSE_MORGANS` (`0.00025` M = `0.025` cM) and at most
`SITE_EXCHANGE_MAX_COARSE_SITES` (`25`) objective sites, falling back to single-site resolution wherever adjacent
objective sites are further apart than `0.025` cM (exact chromosome-mirror symmetric and 0/1 REF/ALT invariant).
Backward and forward max-plus passes join the best suffix and prefix scores at each cut. They use the refinement
window's float32 gap costs and float64 log emissions. Swapping the two founder labels in the suffix message prices
the same coded panel as the built trial. Only states containing exactly one of the two labels change, including
the two homozygotes. Each row's best three partners suffice to find the best state that avoids both labels.

For each pair, group adjacent coarse cuts whose cohort gain and gain without the strongest sample both exceed
the acceptance quantum. Check eligibility before forming the groups. Retained release families with panels
exclude cuts strictly inside their site spans. Their first site and the boundary after their last site remain
eligible. Equal-F families allow cuts. An interior cut also needs two free prepared-row slots. An ineligible
objective site splits a passing group. For each eligible run of passing cuts, take the highest-gain coarse cut
(earliest on ties) and price eligible sites in its run inside its exact adjacent coarse-grid bracket
`[prev_coarse, next_coarse]` (inclusive, bounded by `[1, M - 1]` at the component ends). Keep the
highest-gain site passing both comparisons. Offer up to 2K candidates in decreasing priced gain, breaking ties
by a, b and t.

Score each offered trial exactly under F on every sample. The cohort gain and the gain after removing the
strongest sample must both exceed the fixed-K acceptance quantum, 2^-9 nats. Commit the largest passing gain,
breaking ties by a, b and t, then price again until nothing passes. A commitment from either exchange pass
triggers the ordinary fixed-K fit. An iteration is published only if its fit converges within the sweep cap,
completes without stopping at the window work limit and preserves the multiset of whole prepared-row paths
restricted to each retained family with panels. A published fit regenerates the equal-F family. Both exchange
passes then run again, ending when an iteration commits nothing. If a fit fails any publication condition, the
step discards that iteration's moves, restores the previous rows and families, and ends.

Let S count samples, L count component sites and K count founders. With Qc coarse and Qr refinement chunks,
the site prices cost O(S [(Qc + Qr) L K^2 + (L / 10) K^3 + C K^2 + R K]) per round, plus request construction
and sorting. C counts distinct refinement cuts and R counts distinct refinement cut/pair requests. Each chunk
runs one backward and one forward pass per sample. At most 2K exact trial scores plus the baseline add
O(S L K^3) work. Backward messages require eight bytes per cut and unordered state per active worker. The
backward messages and the refinement request arrays are each chunked to a 1 GiB budget across all threads.
At K = 30, L = 330,000 and 76 workers, the unchunked messages could use 86.9 GiB. Chunks hold at most 3,797 cuts
in that case. The refinement round also keeps bookkeeping across chunks that grows with the number of eligible
passing groups and falls outside both budgets. At K = 30 and L = 330,000, the per-group arrays have an upper
bound of about 0.66 GiB. The chunk and sample batch boundaries preserve the sample addition order.

The grid, one refinement window per eligible run and the 2K shortlist are search approximations. In a 31-site
synthetic example with a reset probability of about 0.632 per gap, the cut at objective index 15 gains 12.35 nats
but the grid cuts at 10 and 20 each lose 12.35 nats, so the search misses the peak. Where most of the cohort
carries a shared crossover, F can favour the recombinant haplotype as a founder row.

## emissions

See [RC02](./refinement.md#rc02) for the model, decision order, parameters and limits.

## fixed k search

See [RS11](./refinement.md#rs11) for the model, decision order, parameters and limits.

## gains

See [RS03](./refinement.md#rs03) for the model, decision order, parameters and limits.

## guard

See [RS10](./refinement.md#rs10) for the model, decision order, parameters and limits.

## memory

See [RC04](./refinement.md#rc04) for the model, decision order, parameters and limits.

## messages

See [RC05](./refinement.md#rc05) for the model, decision order, parameters and limits.

## objective

See [RS01](./refinement.md#rs01) for the model, decision order, parameters and limits.

## polish

See [RS14](./refinement.md#rs14) for the model, decision order, parameters and limits.
The polish orders candidate window paths by prepared-row bytes in the contig’s canonical allele coding. Row-specific unknown codes retain their identities.

The polish search retains last-problem beam answers and forward-oriented scalar gains within
one fixed-K fit; see [RS15](./refinement.md#rs15), [RS16](./refinement.md#rs16) and
[RS17](./refinement.md#rs17) for the keys and the label-dependent selections excluded from reuse.

## proposals

See [RS04](./refinement.md#rs04) for the model, decision order, parameters and limits.

## reuse inside a search

See [RS19](./refinement.md#rs19) for the restated window results after suffix exchanges, the relabelled message
updates, the shared sweep 0 of a fit's two searches and the reused standing-offer gains, with their exactness
conditions.

## shared switch guard

See [RC08](./refinement.md#rc08) for the model, decision order, parameters and limits.

## tail exchange

The joins and the refinement choose each founder row's path through the prepared rows by F, a max-path score in
which every site is an independent observation of a sample's genotype. Where reads span many sites that
independence fails in a way that matters for the joins: a sample whose reads over a stretch all come from one
homologue repeats the same evidence at every site of the stretch, and F reads the stretch as a change of founder.
With enough such samples F prefers a panel in which two founder rows continue each other's haplotype from some
block on (a chimeric join), and rejects the correct panel. The final assembly therefore ends with a move that F
does not score: after the diplotype and site exchanges, and with no further fit under F, it prices every exchange
of two rows' tails by a read-state score of the cohort and commits the exchanges that pass
(`science/assembly/tail_exchange.py`, `stages/assembly/tail_exchange.py`).

**Score.** Per sample the hidden state at each site F scores is (founder of homologue 1, founder of homologue 2,
read class). Between consecutive sites each homologue keeps its founder or redraws it uniformly with the
refinement's map-derived reset probability (the transition whose stay / move ratio is F's switch cost); the read
class moves by the library's fitted class operator, composed over the sites the sample skips, so read memory
follows the distance actually spanned. The site factor is exp(weight x term): term = log[((1 - eps) sum over
ordered allele configurations of w(configuration) L(configuration) kappa(configuration, class) + eps B) / B], the
class-conditioned form of assembly's centred mixture term, without the floor (`science/painting/read_pairs.py`);
weight is the painting's configured path strength, 1 / `path_divisor` (the move runs before the calibration). The score sums over all paths. It is a tempered
comparison of two panels on the same evidence, not a normalised likelihood: powering the site factor loses the
normalisation over data, and the average of the powered class factors is not the powered mixture term.

The read model is the painting's builder (`ReadEmissionBuilder`), fitted from the evidence records with the run's
read-sharing detection threshold; no calibration product is read, and the laws are those the painting will fit
from the same records. It differs from the painting's use of that model: a fixed exponent per site (the painting
weights bins by their informative sites and corrects for the carried class law), the pre-calibration outlier rate
and the fixed misread rate, each sample's leave-one-out cohort law, the sample's own classes only (no foreign-read
class), and its own class count. A library without read sharing takes memoryless operators and still enters the
score through its site terms; a sample deep at every site has one class.

**Move and acceptance.** For rows a < b and a block cut the candidate keeps both rows before the cut and exchanges
them from the cut on. Because the founder transition is the same for every founder, the candidate's score is the
current panel's forward message before the cut joined to its backward message after it with a and b relabelled:
one forward and one backward pass per sample price every (cut, a, b). The candidate's mass is summed directly from
non-negative terms, so a sample that strongly opposes a candidate enters with full precision.

The score differs from F in more than the read state: it sums over founder paths at a tempered strength where F
maximises at full strength, with no floor. Where the read state makes no difference to a candidate, that remaining
disagreement is not better evidence than F: on real short-read data the score preferred an exchange across a
stretch where two rows are identical that an independent pedigree phasing excludes. The move therefore requires a
read-memory gain besides the score gain. Every candidate is priced a second time under the same chain with the read
class drawn afresh at every site from the carried chain's class law at that site (the same marginal in both scores,
which varies with depth and position; no read memory). A sample's read-memory gain is its score gain minus that, and
a library without read sharing has none. It is a contrast of two panel comparisons on the same reads, and it can
depend on read memory anywhere in the scored component, not only at the cut: redrawing the class on the edge that
crosses the cut alone changes the gains of the two repairs measured against truth by under one nat. The gain
therefore does not rest on reads that span the cut, and it does not say which molecules or which side carry it. A
candidate can also pass while the memoryless score already favours it; the read-memory gain is a required addition
to the score gain, not a replacement for it.

A candidate must pass two tests. Its cohort score gain must exceed the acceptance quantum and stay positive after
deleting its most-gaining sample (the diplotype exchange's rule). Its cohort read-memory gain must do the same and
also exceed the log of the number of candidates the commitment is chosen among (eligible cuts times row pairs,
about 9 nats for 400 blocks and 8 rows). That price is the code length of naming one candidate; it is a hurdle
chosen for that reason, not a calibrated test, and without it the best of thousands of candidates passes on a
small effect of read memory. It is fixed while a gain grows with the number of samples that share a pattern, and it
does not cover the repetition of the search over passes, components and contigs. The largest passing score gain is committed, at the earliest
cut of the contiguous run of passing cuts over which the two rows hold the same prepared row (the same panel); the
scored cut is recorded beside it. The messages are then recomputed and the search repeats until none passes. A
commitment only re-links prepared rows: no allele and no founder count changes. The count, refinement and exchange
records of the earlier assembly steps describe the panel before this move.

**Release families.** The move considers every interior block boundary, including those inside a release family's
range. The final assembly keeps the evaluated family panels as recorded. Each component with a commitment records
an origin map giving the entry row carried by each final row in each block, including the final canonical row
ordering. Founder release uses this map and the painting row maps to recover the paths used for family decisions.
It preserves the resulting continuity cuts and applies the masks and r5 vetoes to the exchanged rows.
See [founder release](assembly.md#u16).

**Parameters.** `[assembly] read_classes` (3, the default; 1 leaves the move off). The path strength and the read-state
settings are the painting's; they and the inputs of the detection threshold are bound in the final assembly's
identity.

**Limits.** The move repairs joins between two rows where modelling read memory changes the verdict. The exchanged
segments come from existing rows and retain their alleles.
Where read memory makes no difference, as across a stretch longer than the reads on which the two rows agree, the
join is left to F. Read memory anywhere near the cut counts, not only reads that span it; only an effect above the
candidate price can commit. The strength is an empirical choice: on known-truth long-read designs the founder errors
removed were similar between a tenth and a half of full strength, though single moves differed, and full strength
committed wrong exchanges. The leave-one-out tests guard against one sample tipping
a sum, not against an error shared by several samples; they also reject an exchange only one sample supports.
A read pattern repeated in many samples on one side of a cut (allelic imbalance, read dropout or mapping errors that
a library shares) can therefore pass the whole rule on a wrong join: a constructed cohort of 60 samples carrying the
same alternating read counts at adjacent sites does (read-memory gain 12.4 against a price of 8.7), although no read
memory crosses its cut. Nor does the rule protect a link that the cohort barely determines: with the panel set to
the true founders on 126 simulated chromosomes of 17 cohorts it committed one wrong exchange, across a
recombination-dense chromosome end where 53 of 60 samples carry a crossover within 1.3 Mb and the score without read
memory already favoured the exchange. On the long-read and mixed-library cohorts of the same control its first
choice undid 78 % of 4,410 planted wrong links exactly.
A library without read sharing cannot commit by construction; a library with short-range sharing can, where its
read-memory gain pays the candidate price. Cost: two scorings per pass (with and without read memory), each O(S L K^2 C^2) plus
O(S B K^3 C) for the candidates, one pass per commitment plus one; samples are processed in batches sized to a
working target of 8 GiB (the builder's parts and depth chain, the site terms, one thread's messages). The target is
not a ceiling: the component's site profile (5 bytes per sample and site), the refinement window and the builder's
tables lie outside it, and a batch is never smaller than one sample.

## ties

See [RS09](./refinement.md#rs09) for the model, decision order, parameters and limits.

## window programme

See [RS05](./refinement.md#rs05) for the model, decision order, parameters and limits.

## window store

See [RC22](./refinement.md#rc22) for the component's window-result store, the polish answers its polish fits share,
concurrent count histories, the digest convention and the memory bounds.

## windows

See [RS04](./refinement.md#rs04) for the model, decision order, parameters and limits.

## work account

See [RS07](./refinement.md#rs07) for the model, decision order, parameters and limits.

## workspace

See [RC01](./refinement.md#rc01) for the model, decision order, parameters and limits.
