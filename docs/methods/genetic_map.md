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

- **Per homologue and per gap.** Local selection redraws at rate r on the gaps between a block's sites; the assembly
  linker evolves both homologues independently via the exact $O(K^2)$ $(T \otimes T)$ transition across each
  emission-site gap ([aj06](assembly.md#aj06)); the refinement objective charges c(rho, K) per changed homologue on
  each sample's own gaps; the painting starts its estimate at the same number (its rate counts changes to another
  founder, r (1 - 1/K) under this model, so the start shares the number and not the scale). The relatedness stage's
  source-ancestry state, which changes only in a meiosis of a hybrid, redraws at 4 (r - 1), an F2 first-order match
  (4 per Morgan).
- **Binned objectives.** Discovery's fixed-K cost, the join and the refinement's proposal surrogate take a maximum
  over paths of evidence summed over the sites of each Morgan bin, with bins starting anew in every block or component:
  - *Discovery* ([di03](discovery.md#di03), [di04](discovery.md#di04)) partitions kept sites into Morgan HMM bins
    ($\Delta M \le 0.025$ cM) and prices each adjacent bin edge $e$ by its exact bin-centre gap
    `penalties[e] = PATH_DIVISOR * c(rho_e, K + 1)` (choosing among the $K$ rows and the unknown copy), charging
    `penalties[e]` for a 1-homologue switch and `2 * penalties[e]` for a simultaneous 2-homologue switch. The
    motivation for `PATH_DIVISOR` (4, the value the painting's path strength uses) is that summed per-site evidence
    overstates what a stretch of sites says about a path because reads span sites.
  - *The join* ([aj01](assembly.md#aj01), [aj02](assembly.md#aj02)) partitions each input component symmetrically into
    equal-Morgan bins ($\Delta M \le 0.05$ cM, with mirror-symmetric coalescing of sparse bins holding fewer than
    `min_bin_sites` sites up to `bin_merge_max_morgans`) and prices each adjacent edge $(t - 1) \to t$ by its
    endpoint-midpoint Morgan gap: assembly's path strength (`ASSEMBLY_PATH_DIVISOR` = 1 where assembly's scoring view
    carries the [read-sharing correction](assembly.md#read-sharing), `PATH_DIVISOR` where it does not) times
    `c(rho_t, K)` for the largest founder count $K$ of the joined components, multiplied by the continuous Morgan
    batch-length factor with sparse-array site guard
    `max(1.0, sqrt(min(L_M / length_reference_morgans, n_sites / length_reference_sites)))`
    (`length_reference_morgans = 0.015` M, `length_reference_sites = 2000` sites: dense WGS and zero-recombination
    coldspots remain governed purely by `L_M / length_reference_morgans`, while sparse arrays with fewer than `2000`
    sites are protected against Morgan penalty inflation; exploratory painting uses half the unmultiplied per-edge
    penalty). The join charges one penalty per change of a sample's unordered pair between bins, whether one homologue
    changes or both.
  - *The refinement surrogate* ([rc03](refinement.md#rc03), [rs05](refinement.md#rs05)) keeps prepared blocks within
    $0.25$ cM as one surrogate bin (splitting wider blocks symmetrically into up to 4 sub-bins) and uses one scalar
    Potts penalty per component: assembly's path strength times `c(rho, K)` at the median Morgan gap between adjacent
    surrogate bin centres for the component's largest row count. It ranks offers only; acceptance uses the objective's
    exact per-homologue per-gap costs.
- **Proposal horizon of the join.** Transitions may skip components while the expected resets inside them, r times
  their mean span in Morgans, stay within the tolerance.

In the join and the refinement surrogate, charging one penalty for an unordered-pair state change is an approximation
of the per-homologue model (and the surrogate's scalar Potts penalty stands for every edge of the component to rank
proposals, before exact site-level scoring). The factor 4 is an empirical constant: with c alone on uncorrected
evidence the join failed on truth (one catastrophic relink); 2, 4 and 8 times c could not be ranked on designs of six
to eight founder haplotypes, where single chromosome-scale junctions decide the totals; discovery and the surrogate
were compared at 1 and 4 times c.

Implementation: [science/shared/copying.py](../../haplotype_reconstruction/science/shared/copying.py),
[science/shared/parameters.py](../../haplotype_reconstruction/science/shared/parameters.py),
[science/discovery/blocks.py](../../haplotype_reconstruction/science/discovery/blocks.py),
[science/discovery/fixed_k/workspace.py](../../haplotype_reconstruction/science/discovery/fixed_k/workspace.py),
[science/assembly/join/emissions.py](../../haplotype_reconstruction/science/assembly/join/emissions.py),
[science/assembly/linker/scan.py](../../haplotype_reconstruction/science/assembly/linker/scan.py),
[science/assembly/refinement/component_workspace.py](../../haplotype_reconstruction/science/assembly/refinement/component_workspace.py).

Parameters by name: `COPYING_RATE`, `PATH_DIVISOR`, `ASSEMBLY_PATH_DIVISOR`, `length_reference_morgans`, `length_reference_sites`. Values and provenance are in the
[generated parameter reference](../reference/parameters.md).

Cost and scope: O(bins) map look-ups for per-edge bin gaps in discovery and joins and for the surrogate's median gap; the cost itself is closed form.
