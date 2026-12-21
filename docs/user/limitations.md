# Limitations and interpretation

The documented scale envelope targets up to **N = 2,500 samples on bounded crops**
and **K = 30 founder haplotypes**. Crop-based evidence does not establish that every
whole-genome dataset, chromosome length or missingness pattern will fit a given
machine. Read the [cost table](../developer/costs.md) for the actual validation
scope, memory terms and measured results.

## Biological meaning

Sample names identify rows. No generation, cohort, sex or sample-metadata file
enters inference. A sequenced founder-cohort individual is not automatically a
known parent, and a cohort label is not individual-level truth. Parent slots are
unordered conventions and carry no sex. Some parents may be unsequenced, ambiguous
or unresolved; inspect parent-state calls and candidate sets alongside exact edges.

Founder rows are inferred haplotypes within a component. Their labels are not
immutable chromosome-wide biological identities. Breaks, continuation ambiguity
and identity flags qualify comparisons across components. Missing alleles and
unobserved-carrier withholding are preserved rather than imputed.

A supplied genetic map is a model input, not observed truth. Recombination output
is conditional on the fixed inferred pedigree and final phase. Uninformative gaps
are not evidence for an absence of recombination. Neither family phase nor the
inferred map feeds back into founder or pedigree inference.

## Model and search approximations

Discovery and assembly fit finite candidate panels with the specified search
orders and budgets. Every other sample is eligible as a parent. The two-parent search
screens donors using the prepared paintings and scores pairs with joint observations
among at most 128 overlapping donors. A tie at the cutoff can reduce this number.
Check `m2_panel_capped`, `omitted_parent_count` and `scored_m2_pairs` in
`pedigree/search_diagnostics.csv`. Similar paths in close relatives can be difficult to
distinguish from an absent parent. The [pedigree error estimates](../methods/pedigree.md#pd18)
come from simulations. The shared 0.1% target does not guarantee that error
rate for every family design or for any particular sample. In a diagnostic
simulation with parents deliberately hidden, 94 of 54,266 statements about
the affected children were wrong (0.173%). The independent check on joint
sets measured a different outcome, the fraction of issuing pedigrees with
any wrong set.

A count can be known even when only one parent can be named. Look for the
other candidates in `pedigree/second_parent_sets.csv`. Only individually
supported identities are used for family phase. Alternatives have no ranking
or individual probability. Choosing an alternative independently for each
child could create an inconsistent pedigree. Family phase releases conditional
calls and can leave phase ambiguous even after a converged fit.

A reported parent-child relationship can have unresolved direction. The
`pedigree/undirected_pairs.csv` table is symmetric in the two roles. No
individual error estimate is available for this rare group. Missing observations
and uncertainty about which copy was transmitted can make direction ambiguous.
Only directed edges reach phase correction and recombination.

Two hard structural boundaries apply in addition to the search budgets:

- **Painting interval mask limit (`science.painting.parameters.MAXIMUM_MASK_STATES = 63`).**
  Painting encodes per-bin label sets as `int64` bitmasks and enforces `S <= 63`
  states per component (`C` trajectory classes plus `BACKGROUND`) at the decode
  boundary (`science/painting/run.py`), raising `InvariantError` if exceeded
  rather than truncating masks. This comfortably covers the `K = 30` founder
  envelope (`S <= K + 1 = 31`).
- **Small-cohort pedigree abstention (`N < 4`).**
  Pedigree rejects `N < 3` analysed samples (`InputError`). At `N = 3` (fewer
  than four analysed samples, or when zero informative contigs or bins exist),
  the budgeted pedigree predictor abstains on every sample: all rows remain
  `unresolved` with candidate risks of `1`, `reach.assessable` is `false`, no
  edges or second-parent sets are issued, and `pedigree/search_diagnostics.csv`
  records zero scored parents and pairs.

The [methods pages](../methods/index.md) name each carried rule and approximation.
The following cost exceptions are explicit in the current release:

| Exception | Retained behaviour | Meaning at K = 30 |
|---|---|---|
| 0 | Rare context-coded local-selection screening, O(K⁵) per round | K⁵ is 24,300,000; this is an algebraic factor, not a measured operation count or runtime |
| 0c | Discovery fitting O(N L K⁴), bounded replacement/archive/iteration searches; local-selection backstop O(N L K³ (K + L)) and context snaps O((K + L)²) passes | K⁴ is 810,000 and K³ is 27,000; full cost also depends on sample/site counts and the recorded search path |
| 0e | Four worst-case costs above cubic in K: assembly joins' structural screening, refinement window fixing, painting label-continuity checks, founder-refit ties | Carried exactly as retained review candidates; none binds on the validation inputs; see the [cost page](../developer/costs.md#exemptions-and-exceptions) |

<!-- cost verdicts: summarized from the current cost table -->

The [cost table](../developer/costs.md) separates the active stages from the additional calculations on supplied pedigree scores. The refinement-search gate remains provisional. The following rows have a retained exemption, exception or explicitly accepted above-cubic pass cost:

| Stage | Scope | At K = 30 |
|---|---|---|
| [discovery.fit](../methods/discovery.md) | exemption 0c | K⁴=810000; 50 iterations; ≤2 trajectories/start |
| [discovery.search](../methods/discovery.md) | exemption 0c | 810000 N L; exact switch 12; 48/96 replacements; 6 panels/K; 50 iterations |
| [selection.fit](../methods/selection.md) | exemption 0c | K²=900; snaps(140+2L)²; L400 release 393625600 bytes |
| [selection.search](../methods/selection.md) | exemptions 0 and 0c | K⁵=24300000/round; 27000 N L(30+L); N2500 B100 S31=1922000000 bytes |
| [assembly.joins](../methods/assembly.md) | above cubic: exception 0e ([AJ17](../methods/assembly.md#aj17)) | K30 N2500 m2000 emissions≈18.6GB; direct-route finite-grid quartic trend carried; retained review candidate |
| [assembly.shadow_refits](../methods/assembly.md) | natural domain; repeated rounds can be quartic | 30 seed fits/round; shadow budgets unchanged |
| [refinement.search](../methods/refinement.md) | above cubic: exception 0e ([RS05](../methods/refinement.md#rs05), [RS07](../methods/refinement.md#rs07)) | K30 N2500 polish≈3.7GB; canonical-fixing worst case carried; retained review candidate |
| [refinement.count](../methods/refinement.md) | natural domain; quartic worst-case pass | up to 30 eligible fits/round; ≤2048 shadow scores/member |
| [painting.coalescence](../methods/painting.md) | above cubic: exception 0e ([PR17](../methods/painting.md#pr17)) | N2500 K30 links 2000≈1e11 gain operations; quartic candidate checks carried; retained review candidate |
| [founder_refit](../methods/refit.md) | above cubic: exception 0e ([FR04](../methods/refit.md#fr04)) | K⁴=810000; K⁵=24300000/site/phase; observed≤3 rounds,≤2 tie members; retained review candidate |

Kernel slopes cover the probed kernels only; count rounds do not establish a cubic bound for a complete pass.

<!-- end cost verdicts -->

The parameter reference gives the exact caps, defaults and provenance. The
[accretion register](../developer/accretions.md) distinguishes retained diagnostics,
accepted exceptions and candidates for a later scientific revision. They are not
silently replaced to meet a performance target.

## Validate the intended use

Use simulations with independent recorded truth to measure accuracy. Without
truth, inspect competing-candidate margins, chromosome consistency, missing-parent
states, unresolved calls and legitimate negative controls. A better headline
metric alone does not validate a model. The quick-start example checks wiring;
it is too small and artificial to establish performance or pedigree accuracy.

Assembly and refinement now fit every eligible count hypothesis. This removes the former nine-candidate admission limitation, including a demonstrated TroMau K10 omitted endpoint. It increases work: O(K) fits give O(N L K³) per count round under the fixed-K work model, and successive deletion rounds give a quartic worst-case pass. Fixed-K search, window and shadow limitations remain as documented in [costs](../developer/costs.md#natural-domain-count-refits). The separate zero-gain cleanup pre-pass is removed; the ordinary count rule decides deletions.
