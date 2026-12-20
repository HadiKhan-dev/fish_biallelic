# Conditional recombination maps

Recombination follows released meiosis chains under the fixed inferred pedigree. Called parity determines conditional Poisson/Haldane interpolation between markers; it is not a posterior computed from the chain model. E is parent edges, B chain bins, L sites and J admitted junction loci. Missing exposure remains missing. Reference-order junctions are diagnostics and do not mask or refit the map.

The sections below identify semantic units, not separately configurable pipeline steps. [Outputs](../user/outputs.md), [record contracts](../reference/records.md) and [costs](../developer/costs.md) describe their public boundaries.

<a id="rc01"></a>
## rc01 Breakpoint table (shared reader; protected intervals and order breakpoints)

Parse the breakpoint table in file order with one-based inclusive coordinates, comments and validated bounds. Ordinary intervals protect their whole span; a reversed_segment reason identifies an inversion whose two endpoints protect phase. Bind parsed content rather than the file path. The reader is an input adapter; scientific functions consume the immutable table.

Implementation: [stages/inputs/breakpoints.py](../../haplotype_reconstruction/stages/inputs/breakpoints.py), [contracts/recombination.py](../../haplotype_reconstruction/contracts/recombination.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(rows). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="rc02"></a>
## rc02 Breakpoint axis split, chain bins and segments, reversed-segment flags

Enumerate ordinary intervals then inversion endpoint points. Convert each to half-open coordinates and widen cumulatively to overlapping component bins in component order. Mask those widened regions, cut at their right ends and rebuild segment IDs along valid sites. Inversion interiors are not automatically masked, although widened endpoints can cover them. Derive chain-bin segment/reset flags and remap reported spans to assembly components.

Implementation: [science/recombination/junctions.py](../../haplotype_reconstruction/science/recombination/junctions.py), [stages/recombination/tasks.py](../../haplotype_reconstruction/stages/recombination/tasks.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(intervals x components x log B + L). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="rc03"></a>
## rc03 Chain following: called crossovers, reported intervals, callable spans, marker counts

Walk released, valid chain bins and follow only consecutive released markers within the same reset stretch. Merge contiguous callable spans and call a crossover when source changes, reporting the inclusive outer-bin interval and a joint support lower bound. An isolated released bin contributes no followed span. Missing interior bins remain explicitly unresolved; even numbers of changes between markers cannot be identified.

Implementation: [stages/recombination/tasks.py](../../haplotype_reconstruction/stages/recombination/tasks.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(M); O(E M). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="rc04"></a>
## rc04 M2 conditional map: map bins, genetic coordinates, expected crossovers and exposure per meiosis

Build map bins from the first/last site and segment changes. For each nonreset marker interval, use called parity with the Poisson/Haldane conditional count: even and odd intervals have distinct expectations. Spread expected counts by supplied genetic mass, or uniformly in physical distance when no positive mass exists. An odd zero-mass interval still contributes a crossover. Exposure is one meiosis per covered base. These are conditional bridge interpolations, not chain-posterior means.

The expected count of an interval is conditional on the working map. Let lambda be the interval's genetic length in Morgans on that map: the supplied map inside its knots, and the fallback rate times the physical distance beyond them and on a contig without a map. An interval of even parity adds lambda tanh(lambda) expected crossovers and an interval of odd parity adds lambda / tanh(lambda), which tends to 1 as lambda tends to 0. The reported rate is this one conditional expectation; no map is fitted to the parities and nothing is iterated. It is unbiased when the working map is right. While lambda is small it depends on the working map only through terms of order lambda squared. As lambda grows both expectations tend to lambda, so across long stretches without a released marker the reported rate tends to the working map's own rate. Under the Poisson model, with a true rate of 2 cM/Mb and a working rate of 5 cM/Mb, the expected reported rate is 2.05 cM/Mb for markers 250 kb apart and 2.96 cM/Mb for markers 5 Mb apart. Sparse parities do not identify a rate in every fine map bin, whatever the estimator. The called rate of [rc05](#rc05) uses the parities alone: the working map does not set its level, and it misses every even number of crossovers within an interval (1.99 and 1.81 cM/Mb expected in the same two cases). Reports keep both rates so that the two can be compared.

Implementation: [science/recombination/map.py](../../haplotype_reconstruction/science/recombination/map.py).

Parameters by name: `bin_bp`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(markers x bins touched); O(E bins). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="rc05"></a>
## rc05 Map aggregation and map units

Sum expected counts and exposure over edges in the declared array reduction order. Derive rate from expected crossovers per meiosis-base and retain NaN where exposure is absent. Integrate only covered physical length for observed cumulative cM; distribute called events separately for the called-rate table.

Units: exposure is in meiosis-bp, so expected crossovers divided by exposure is crossovers per meiosis and base, that is Morgans per bp; multiplying by 1e8 gives cM/Mb (one crossover per 1,000,000 meiosis-bp is 100 cM/Mb). The called rate is the called crossovers of the bin times 1e8 divided by the callable exposure, also in cM/Mb. The genetic length of a bin's covered sequence is its rate times its covered bp divided by 1e6, in cM, and the cumulative column sums that length along the contig. The summary's crossover count is the number of called crossovers.

Implementation: [science/recombination/map.py](../../haplotype_reconstruction/science/recombination/map.py).

Parameters by name: `bin_bp`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(E bins + calls). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="rc06"></a>
## rc06 Reference-order junction detector (report only)

Place a triangular density over each reported call interval. Sweep the endpoint and midpoint
events, resetting at uncovered gaps. Separate modes at the intervening minima and merge from the
highest saddle down when it reaches half the smaller component maximum. Assign calls by the basin
containing their centre, split disjoint groups, then apply the distinct-parent minimum.

Within a locus count switches modulo two per edge. A callable edge stays undecided if another
group's reported switch could fall inside the decoded span, even if that group was discarded.
Keep parents with zero odd offspring in the likelihood. Search for paired loci using upper bounds
on possible discordance scores. Compare both directions. Report the actual number of locus pairs
and subtract the log of the larger of that count and the spatial reference family. The penalty
can grow when the actual count exceeds the reference. Membership remains discrete at a saddle
tie and the resulting flag is a diagnostic.

Implementation: [science/recombination/junctions.py](../../haplotype_reconstruction/science/recombination/junctions.py).

Parameters by name: `minimum_parents`, `hotspot_switch_probability`, `flag_log_likelihood_ratio`, `SWITCH_GRID_SPEC`, `DISCORDANCE_GRID_SPEC`. The fixed profile specifications give inclusive probability endpoints and point counts; flip symmetry bounds switching at 1/2, and the discordance floor allows isolated discordant meioses. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

For C calls the peak sweep and sorting cost O(C log C). The decidability table holds
O(J E) entries for J loci and E edges. Sparse score bounds can eliminate most candidate pairs.
Without pruning the exact comparison can visit all J(J−1)/2 pairs.

<a id="rc07"></a>
## rc07 Recombination stage orchestration, record, identity, rerun and summary

Require released chains conditioned on exactly the supplied parent-edge digest. Bind recombination settings and breakpoint content before work, publish the contig result and format summaries from checked records. Reuse a matching publication and refuse an incompatible binding, including in a copied completed run. Alternative settings require an independent checkpoint root. Report phase convergence and missing exposure explicitly; no coverage field or diagnostic junction call substitutes for chain evidence.

Implementation: [stages/recombination/records.py](../../haplotype_reconstruction/stages/recombination/records.py), [stages/recombination/tasks.py](../../haplotype_reconstruction/stages/recombination/tasks.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(E M + L). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.
