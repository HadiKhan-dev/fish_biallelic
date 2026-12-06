# Genetic coordinates

A map is one working map: a supplied map's knots, extended at the fallback rate beyond them and on map-free contigs. Positions are bp; internal cumulative distance is Morgans, and files use cM. The pedigree's material and the relatedness support units are measured on this working map.

The sections below identify semantic units, not separately configurable pipeline steps. [Outputs](../user/outputs.md), [record contracts](../reference/records.md) and [costs](../developer/costs.md) describe their public boundaries.

<a id="ec27"></a>
## ec27 Genetic map: piecewise-linear cumulative map, fallback rate, files, identity, Haldane fraction

Validate strictly increasing map positions and nondecreasing cumulative cM without sorting or repair. Interpolate cumulative Morgans between knots and extend both tails continuously at the fallback rate; use direct interval distance when map-free. The common Haldane function uses expm1 to evaluate the small-distance recombination fraction without cancellation.


Implementation: [contracts/genetic_map.py](../../haplotype_reconstruction/contracts/genetic_map.py), [stages/inputs/genetic_map.py](../../haplotype_reconstruction/stages/inputs/genetic_map.py), [stages/configure.py](../../haplotype_reconstruction/stages/configure.py).

`[genetic_map] rate_estimate` decides what the run's two genome-wide rate estimates may change. Both stand in only for the fallback rate: contigs without a map file and the stretches beyond a map file's knots; a map file's own distances are never rescaled, so a genome fully covered by map files has the same map in every mode. With `adopt`, the relatedness stage may replace the fallback rate by its estimate ([rl20](relatedness.md#rl20)); the working map of every later stage then uses it. The painting estimate never changes the working map: with `veto` (default) the pedigree releases only what both the working map's and the estimated map's material regimes release, with `adopt` it may apply the estimated map's regime ([map scale](pedigree.md#map-scale)), and with `ignore` nothing reads either estimate.

Parameters by name: `rate_cm_per_mb`, `rate_estimate`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(log M). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="cp01"></a>
## cp01 Copying process: one cost of an ancestry change for every stage

A homologue copies one of K founders. Across a gap of d Morgans on the working map it resets with probability
rho = 1 - exp(-r d) and then copies a founder drawn uniformly, so its transition is (1 - rho) I + rho / K: it changes
founder at r (1 - 1/K) per Morgan. Relative to staying, a change to a given founder costs
c(rho, K) = log(1 - rho (1 - 1/K)) - log(rho / K) nats. r is the rate of resets per Morgan per homologue: one declared
number for the run, 2, the scale of an F2 cross, whose homologues have passed through two meioses since the founders.
A reset is a modelling device, not a crossover (a crossover can stay within a founder), and other crosses have other
histories; across a short gap the cost depends on r through its logarithm, so a factor of two in r moves it by 0.7
nats. The painting
estimates its own rate of changes per component and reports it.

Every stage that prices a change reads this model.

- **Per homologue and per gap.** Local selection redraws at rate r on the gaps between a block's sites; the
  refinement objective charges c(rho, K) per changed homologue on each sample's own gaps; the painting starts its
  estimate at the same number (its rate counts changes to another founder, r (1 - 1/K) under this model, so the
  start shares the number and not the scale). The relatedness stage's source-ancestry state, which changes only in
  a meiosis of a hybrid, redraws at 4 (r - 1), an F2 first-order match (4 per Morgan).
- **Binned objectives.** Discovery's fixed-K cost, the join and the refinement's proposal surrogate take a maximum
  over paths of evidence summed over the sites of each bin. They charge one scalar per change of a sample's
  unordered pair between bins: path divisor x c at the unit's typical gap between bins, the median map distance
  between the centres (middle sites) of adjacent bins as the objective cuts them, bins starting anew in every
  block. The motivation for the path divisor (4, the value the painting's path strength uses) is that summed
  per-site evidence overstates what a stretch of sites says about a path, because reads span sites; its value is
  empirical. The join and the surrogate read assembly's own strength instead: the cost alone
  (`ASSEMBLY_PATH_DIVISOR`, 1) where assembly's scoring view removes the repeated heterozygote penalty that shared
  reads cause ([assembly evidence view](assembly.md#read-sharing)), the path divisor where the view is not
  corrected; discovery keeps the path divisor. The join's K is the largest founder count of the joined components, at every level of the
  hierarchy; a batch-length factor outside this model multiplies its penalty for long batches (assembly methods,
  aj02), and its exploratory painting, a proposal device, runs at half the unmultiplied penalty. Discovery's copy chooses
  among the K rows and the unknown copy. The surrogate's K is the component's largest row count; it ranks offers
  only, and acceptance uses the objective's own per-gap costs.
- **Proposal horizon of the join.** Transitions may skip components while the expected resets inside them, r times
  their mean span in Morgans, stay within the tolerance.

These binned forms are approximations of the model, chosen on known-truth designs. They charge the same for one
changed homologue and for two. One scalar stands for every gap of a unit, so a long gap or a recombination hotspot
inside a block, batch or component is priced at the unit's median gap. The factor 4 is an empirical constant: with c
alone the join failed on truth (one catastrophic relink); 2, 4 and 8 times c could not be ranked on designs of six
to eight founder haplotypes, where single chromosome-scale junctions decide the totals; discovery and the surrogate
were compared at 1 and 4 times c.

Implementation: [science/shared/copying.py](../../haplotype_reconstruction/science/shared/copying.py),
[science/shared/parameters.py](../../haplotype_reconstruction/science/shared/parameters.py),
[science/assembly/join/emissions.py](../../haplotype_reconstruction/science/assembly/join/emissions.py),
[science/discovery/fixed_k/workspace.py](../../haplotype_reconstruction/science/discovery/fixed_k/workspace.py),
[science/assembly/refinement/component_workspace.py](../../haplotype_reconstruction/science/assembly/refinement/component_workspace.py).

Parameters by name: `COPYING_RATE`, `PATH_DIVISOR`, `ASSEMBLY_PATH_DIVISOR`. Values and provenance are in the
[generated parameter reference](../reference/parameters.md).

Cost and scope: one pass over a unit's blocks and O(bins) map look-ups for the typical gap in the join and the surrogate; discovery maps a block's discovery sites (at most a few hundred); the cost itself is closed form.
