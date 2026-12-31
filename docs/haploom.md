# Haploom

**Founder count.** The development target is reliable inference through
20 distinct founder haplotypes. The search can return a larger panel.
Treat results above 20 as exploratory. Even within the supported range,
poorly represented or indistinguishable founders may remain unresolved.

To infer founder haplotypes from allele depths and a genetic map, start
with [local founder discovery](haploom-discovery.md). The worked example
follows a small synthetic VCF through quality control, family inference
and selection of a panel for each marker block. It shows how to look up a
founder allele, a competing panel and an unresolved call. The
[local evaluator](haploom-discovery.md#evaluate-a-simulated-discovery-run)
checks matching and coverage against the hidden truth of a simulated run.

Continue with [chromosome assembly](haploom-assembly.md).

See also [running and resuming experiments](haploom-execution.md),
[simulation and scoring](#generate-a-cross-and-evaluate-predictions),
[simulation settings](haploom-simulation.md) and
[the single-chromosome control](#simulate-a-specified-cross).

## Does a transmitted copy change across a gap?

Two alternative pairs of donor homologues agree at a central marker. Either pair
can explain the individual flanks. A gamete observed on both flanks can favor
one connection over the other. The [example input](examples/transmission.json)
asks how much that preference tells us about the transmission.

From the checkout, run either command with Python 3.10 or newer. This calculation
uses the standard library, one CPU and no cluster services.

```sh
bin/haploom transmission docs/examples/transmission.json
python -m haploom transmission docs/examples/transmission.json
```

A successful run emits JSON to standard output and exits with status 0. Input
errors exit with status 2 and a message on standard error. The commands read
unquoted JSON numbers, with floating-point values in binary64. A nonzero JSON number that rounds to zero
is rejected, since a zero likelihood excludes that state. Rescale a set of
relative likelihoods by a common factor across all competing states for the
same observation before writing JSON. For a wider dynamic range use a Python
interface accepting log likelihoods where available. The Python API raises
`ValueError` if the data are invalid or impossible under all supported panels.

```python
import json
from pathlib import Path
from haploom import transmission

data = json.loads(Path("docs/examples/transmission.json").read_text())
answer = transmission(**data)
print(answer.panel_probability, answer.change_probability)
```

The example gives **24.4% and 75.6%** support for the respective connections.
Conditional on the first, the chance that the endpoints use different donor
copies is 41/122. Conditional on the second, it is 1/42. Accounting for both
connections gives **10%**. This last result coincides with the prior because
of the symmetry of this example. Picking just the more likely connection would
give 2.38%. An endpoint change concerns the parity of crossovers. It cannot
distinguish one crossover from three.

## Contract

Use one linked region with ordered markers. All sequences are read only.
Alternatives, gametes and sites retain input order. These are specified
conditional hypotheses, with no assertion about a real donor's identity.

| Input | Meaning |
| --- | --- |
| `panels` | H alternatives × 2 homologues × L sites. Each entry is an integer allele 0 or 1. The same two rows continue through the region within each alternative. |
| `intervals_morgans` | L − 1 nonnegative finite genetic distances in Morgans, one between consecutive markers. Divide cM by 100. Zero gives exactly zero probability of a change. |
| `likelihoods` | G gametes × L sites × 2 alleles. Each pair gives nonnegative relative likelihoods for observing the evidence given allele 0 or 1. Use [1, 1] for missing evidence. |
| `prior` | H nonnegative finite relative masses, with positive total. Supply one mass per alternative. If a hypothesis is repeated, divide its mass among its equivalent representations. |

H, G and L are positive. Conditional on the panel, meioses are independent.
Conditional on a transmitted path, observations are independent across sites.
A read contributing correlated evidence at multiple markers requires a different
likelihood construction before it can support such a calculation. This example
does not take per-site read counts as phased observations.

| Output | Meaning |
| --- | --- |
| `panel_log_likelihood` | Natural log of the joint observation likelihood for each panel, retaining the supplied likelihood scales. An impossible panel has a null entry. |
| `panel_probability` | Posterior mass of each panel given all gametes, normalized over the supplied alternatives. |
| `conditional_change` | H × G probabilities of a different final copy given each panel. An impossible panel has a row of null entries. |
| `change_probability` | G probabilities averaged over the shared posterior on panels. |

The immutable Python result uses tuples and `None` for null. Likelihoods
must use the same scale across alternatives. A possible panel given zero
prior mass still has a conditional result.

## Calculation and cost

[Transmission](../haploom/transmission.py) starts uniformly on either copy.
Independent Poisson crossovers with mean d over a gap of d Morgans give an
odd count with probability (1 − exp(−2d))/2. For each starting copy, propagate
two current-copy masses with this probability of changing and multiply by the
new allele likelihood. Keep all four masses in log space. Sum the off-diagonal
masses and divide by the total to get the conditional endpoint change.
Multiply the gamete likelihoods **before** averaging over panels. An independent
choice of panel per gamete would describe a different experiment.

A zero-distance tract cannot switch copies. A path with very little mass
early in the tract can become the only survivor at its end. On long chains,
separate each positive emission into an exact power of two and a mantissa.
Accumulate the log mantissas with a correction for rounding, separately on
each copy through the plateau. Apply their contrast to the incoming odds.
Advance at each positive distance, centering the four log masses and
retaining the removed scales. Combine exponents across gametes before
conversion to natural log units. Carry small residuals through posterior
normalization. Two reported log likelihoods can round to the same value
while a small difference still informs the posterior. A zero posterior
from rounding or a zero prior need not mean impossible evidence. Consult
the null mask.

For at most 16 total panel × gamete × site visits, direct evaluation of the
same four log masses avoids array and compiler setup. This includes the
example above. Larger calls use NumPy and cached Numba kernels. The cutoff
is a performance choice near the measured array crossover. It is fixed
across thread grants. First use can include compilation or a cache load.
Supply finite binary64 distances, weights and likelihoods. An extended
precision distance or likelihood that would become zero on conversion
is rejected. Represent missing evidence by equal positive likelihoods.

The Python keyword `threads` defaults to one. Give a larger positive
integer grant to split panel and gamete pairs within one call. Use up
to the configured Numba thread limit, accounting for concurrent processes.
The team is bounded by the number of independent chains. A chain's sites
remain ordered. Each chain writes its own result. The caller's thread
setting is restored before the ordered panel and gamete reductions.

The calculation takes O(H G L) work, with O(1) forward state per active
chain. Inputs use O((H + G)L) space. Lists can first produce temporary
arrays, such as int64 panels, which overlap with conversion to contiguous
int8 alleles, binary64 likelihoods and gaps. Allow space for these arrays
and validation masks as well as O(H G) results. The compiled path holds four float64 values per
chain before reduction and uses O(G) temporary space per panel. Compatible
dense inputs are shared across threads. The command loads its JSON in
memory. It compares explicitly listed hypotheses without searching for
alternative panels.

Run the focused tests from the checkout on Linux with Python 3.14,
standard library Zstandard, pytest, NumPy, SciPy, Numba, threadpoolctl,
cyvcf2 and pysam. The tests use pysam as a second interface
to check the variant files. The simulator also uses pysam for BGZF and CSI output.

```sh
PYTHONPATH="$PWD" python -m pytest --noconftest --rootdir=. -c tests/pytest.ini tests/haploom
```

## Which connections between blocks fit the diploid evidence?

Run the [three-block example](examples/continuity.json) with Python and NumPy.
This small comparison uses one CPU. It reads one JSON object and writes one
JSON result, with the same exit statuses as the transmission command.

```sh
bin/haploom continuity docs/examples/continuity.json
```

Two independent diploids provide evidence about the same two possible
connections. Both start on local row 0 twice. On the right the first sample
has row 0 twice and the second has row 1 twice. Their middle observations are
different. The first has no information there. The second has one of each row.

Consider any two blocks at a time and multiply their likelihoods across samples.
The connections tie in each such comparison. Over all three blocks the first
sample favors the straight connection, with likelihoods 0.1681 and 0.0081.
The second has likelihood 0.00405 under either connection. With equal prior
masses, the posterior probabilities are **1681/1762 and 81/1762**.
The example shows what can disappear if two-block scores are pooled too soon.

### Conditional model

A panel is a list of founder paths. A slot identifies one path across all
blocks. Two copies independently choose uniform initial slots. In each gap
each copy keeps its slot with probability 1−q and otherwise redraws uniformly
among all K slots. Thus its chance of ending in a different slot is q(1−1/K).
The supplied q is a probability in this controlled model. Inferring q from a
map or interpreting a slot change as a physical crossover requires a separate
biological model.

Block observations are independent given the diploid states. The [calculation](../haploom/continuity.py)
maintains the joint weight of each ordered slot pair. It applies the two copy
transitions together, then multiplies by the next block's likelihood. Summing over
the final pair includes all compatible histories, even two simultaneous
redraws. The panel comparison additionally assumes independent samples given
the panel. It multiplies their likelihoods before applying the panel prior once.
Shared reads spanning blocks and related samples can violate these assumptions.

| JSON input | Meaning |
| --- | --- |
| `likelihoods` | B blocks, each an N × R × R array, with its own local row count R. For each sample the symmetric matrix gives relative likelihoods conditional on its ordered local row pair. Use finite nonnegative numbers. Ones are neutral, zeros impossible. |
| `panels` | H hypotheses, each a K × B integer matrix. Entry (i,b) selects the zero-based local row of slot i in block b. Counts K may differ. A local row may be repeated or absent. |
| `reset` | B−1 supplied redraw probabilities in [0,1]. A zero prevents any redraw in that gap. |
| `prior` | One finite nonnegative relative weight per hypothesis, with positive total. Split weight among repeated representations of an equivalent hypothesis. |

Use positive dimensions and the same observations, ordering of samples and
likelihood scales for all hypotheses. A missing observation has a constant
likelihood. A missing founder sequence requires its own observation model.
Uniformly duplicating every path leaves the likelihood unchanged, even though
the probability of changing between duplicate slots can differ. This comparison
cannot identify founder count from such a difference.

The Python functions take **natural log likelihoods** in `blocks`. Use zero
for a neutral entry and negative infinity for impossible evidence. The command
converts the ordinary likelihoods in its JSON input. Inputs are read only.
Supply real numbers without masks. Probabilities, weights and log evidence
must fit in float64. A positive reset must remain positive on conversion.

```python
import json
from pathlib import Path
import numpy as np
from haploom.continuity import compare_paths, path_log_likelihood

data = json.loads(Path("docs/examples/continuity.json").read_text())
with np.errstate(divide="ignore"):
    blocks = [np.log(matrix) for matrix in data.pop("likelihoods")]
support = compare_paths(blocks, **data)
per_sample = path_log_likelihood(blocks, data["panels"][0], data["reset"])
```

`path_log_likelihood` returns a new length-N array of log likelihoods for
one specified panel, preserving sample order. Its elements can be negative
infinity. `compare_paths` returns immutable tuples `panel_probability` and
`panel_log_likelihood` in hypothesis order. An impossible hypothesis has
zero mass and a null joint log likelihood (`None` in Python). Invalid inputs
or a comparison with zero total support raise `ValueError`. Probabilities
condition on the supplied alternatives. Omitted alternatives receive no
evaluation. No founder search or pedigree decision occurs here.

The two copies have interchangeable roles. For a symmetric matrix of
ordered weights M, let r be its row sums and S its total. With a = 1−q and
u = q/K, the predicted weight of (i, j) is
`a² M[i,j] + au (r[i] + r[j]) + u² S`. This includes both orders of an
off-diagonal pair in S. The implementation stores one triangle and works
in logs so even two very unlikely redraws can retain finite log evidence.
An exactly uniform state distribution stays uniform at every redraw rate.

Across gaps with zero reset, the calculation accumulates log evidence
separately for each pair. A later observation can rule out the current
leader. At a redraw or the final block it removes the largest surviving
log weight, retaining the shift and its rounding residual. It centers both
parts before applying prior odds. At extreme scales the displayed absolute
logs alone can conceal a difference. Keep cumulative log weights and
within-path contrasts within binary64 range and precision for the distinctions
of interest.

One panel takes O(N B K² + N Σ R_b² + K B) work and
O(N (K² + max R_b²) + K B) working space beyond inputs. Sum work over
panels. Only the largest working set and O(H) summaries are needed. The
calculation groups up to eight resident block views per call to the kernel.
A block requiring conversion ends the group. Use aligned C-contiguous
float64 arrays for large inputs. The command holds both the JSON and
its log conversion in memory.

Both Python functions accept the optional keyword `threads=1`. Increase
it within the CPU budget and Numba thread limit to share independent
samples across a team. The caller's thread setting is restored on return.
The example runs directly using NumPy. Numba is required above 24 ordered
sample, block and slot-pair combinations per panel, or 24 entries in any
one input block. The first call can include compilation or a cache load.
To bound memory, supply groups of complete samples to `path_log_likelihood`.
Combine the evidence across groups before applying the shared panel prior.

## Which parents could explain one child's observation?

The [four-candidate example](examples/parents.json) shows why individual
support cannot identify a pair. Run it with Python and NumPy on one CPU.

```sh
bin/haploom parents docs/examples/parents.json
```

The child is heterozygous at two sites. The four other individuals transmit
00, 11, 01 and 10 respectively. The possible pairs of sampled parents are
**00 with 11** and **01 with 10**. Each individual has the same support.
Multiplying the four marginal probabilities and normalizing over distinct
pairs would give two thirds of the mass to impossible pairings.

Here each count of sampled parents starts equally likely. A missing parent
contributes any of the four states with equal probability. The likelihoods
for zero, one and two sampled parents are 1/4, 1/4 and 2/6. Their posterior
probabilities are **30%, 30% and 40%**. Each possible pair gets 20% overall.
If independent evidence resolves the phase to 00 with 11, the count
probabilities stay the same while that pair alone receives the full 40%.

### Condition on predictive gamete probabilities

Supply one region, a designated child and **every other sample** as a candidate.
Each candidate has a predictive distribution over K possible transmitted
states, derived without this child's observation. Given the identities and
these distributions the two transmissions are independent. Correlated
uncertainty between relatives may require a joint model. Each unsampled parent
draws independently from the supplied population distribution. A sampled
candidate with missing data remains eligible and needs its own predictive law.
The prior chooses the sampled count, then a uniform subset of that size,
without replacement. A person cannot fill both positions.

| Field | Meaning |
| --- | --- |
| `likelihood` | Symmetric K × K relative likelihood of the child's observation given an ordered pair of states. Use ordinary finite nonnegative numbers in JSON. One constant positive matrix leaves the prior unchanged. |
| `gametes` | M × K relative weights, one row per candidate in input order. Require M ≥ 2 and K ≥ 1. |
| `population` | K weights in the same state order for a missing contributor. |
| `count_prior` | Three weights for zero, one and two sampled parents. |
| `anchor` | Zero-based index of the candidate whose joint pair probabilities to return. This choice has no effect on the posterior. |

Use finite nonnegative weights with a positive total for every distribution.
The [Python function](../haploom/parents.py) takes natural log likelihoods,
with negative infinity for impossible states. Other inputs retain their JSON
meaning. Inputs are read only. Use real values without masks. Weights and
finite log likelihoods must fit in float64. A positive weight must remain
positive on conversion. The scorer subtracts a common attainable log
likelihood before rounding wide integer contrasts. Supply relative logs
that still distinguish the relevant states in the original input. Invalid
inputs and impossible conditioning raise `ValueError`. The command uses
the same exit statuses as above.

```python
import json
from pathlib import Path
import numpy as np
from haploom.parents import parent_support

data = json.loads(Path("docs/examples/parents.json").read_text())
with np.errstate(divide="ignore"):
    likelihood = np.log(data.pop("likelihood"))
support = parent_support(likelihood, **data)
print(support.count_probability, support.pair_probability)
```

The result has four fresh arrays. All probabilities include uncertainty in
the sampled count. The last three arrays follow candidate order.

| Output | Event | Example |
| --- | --- | --- |
| `count_probability` | Count is 0, 1 or 2 | [0.3, 0.3, 0.4] |
| `single_probability` | This individual is the only sampled parent | [0.075, 0.075, 0.075, 0.075] |
| `presence_probability` | This individual is a parent regardless of the other parent's identity | [0.275, 0.275, 0.275, 0.275] |
| `pair_probability` | This individual and the anchor form the unordered pair | [0, 0.2, 0, 0] |

For normalized laws x and y and likelihood matrix E the conditional evidence
is xᵀ E y. Summing over the other donors before the last multiplication gives
each person's joint support without materializing all pairs. For each state
the scorer keeps the total weight and a separate sum excluding a largest
contributor. This protects very rare partners when that donor is excluded.
Any other donor accounts for at most half the total, so its own contribution
can be removed safely. Each pair contributes to two people. Divide the sum
of pair contributions by two for the count calculation.

If all state pairs have the same finite log likelihood, the count posterior
is exactly the prior distribution. Every individual has the same chance of
inclusion. This is the expected sampled count divided by M. All distinct
pairs share the two-parent mass equally. Tiny probabilities in the final
float64 arrays may round to zero.

The example uses the same calculation directly to avoid compiler startup.
Nonconstant evidence with M K² above 64 uses cached Numba kernels. First
use can include compilation or a cache load. In Python, `threads=1` is the
default. A larger value within the CPU budget and Numba limit can reduce
latency by dividing candidates among threads. The previous limit is restored
on return. For many independent queries, schedule different children together
and include each query's working memory in the budget.

One child and one anchor cost O(M K²) work, O(M K + K²) scratch and O(M)
output. One such comparison for each of N children costs O(N² K²). Querying
all anchors for all children would introduce cubic work. The command also
holds the input JSON and its numeric conversion. This conditional comparison
cannot establish direction by swapping child and parent. The two calculations
would condition on different observations. It gives no calibrated pedigree
decision or whole-chromosome likelihood.

## How accurate are these calls, and what was withheld?

Use the [score example](examples/score.json) with Python and NumPy on one CPU.
Supply known diploid truth and predictions in exactly the same sample and
site order. This operation is for evaluation only. Keep the truth file away
from inference.

```sh
bin/haploom score docs/examples/score.json
```

```python
import json
from pathlib import Path
from haploom.scoring import score_diploids

data = json.loads(Path("docs/examples/score.json").read_text())
summary = score_diploids(**data)
```

One call scores a full chromosome for N samples and L ordered sites. Both
dimensions must be positive. The [scorer](../haploom/scoring.py) takes the
same five scientific inputs in Python and JSON. It never changes them.

| Input | Shape | Meaning |
| --- | --- | --- |
| `truth` | N × L × 2 | Fully known integer alleles 0 and 1 in consistent copy order. |
| `calls` | N × L × 2 | Predicted alleles 0 and 1. A −1 in either slot withholds the genotype. |
| `genotype_weights` | N × L × 3 | Relative posterior masses for 0, 1 or 2 copies of allele 1. Each triple must be real, finite and nonnegative and have positive total in float64, even for a withheld call. |
| `phased` | N × L | 1 where phase was released, 0 elsewhere. |
| `breaks` | N × (L−1) | 1 for a phase-set boundary between successive markers, 0 to continue. An unscored site alone never breaks a set. |

Use integer flags in JSON. Python also accepts boolean flags. Supply arrays
without masked entries. Explicitly encode withheld calls as −1 and provide
all truth alleles, posterior masses and phase and boundary flags. Invalid input
raises `ValueError` in Python or gives command exit status 2. Success returns
an immutable record or JSON with the following pooled totals.

- Of five `genotypes` in the example, four are `called_genotypes`, one is
  in `missing_genotypes` and one of the four calls is wrong (`genotype_errors`).
  The last count compares unordered genotypes.
- Four `truth_hets` are heterozygous. Three have the right genotype
  (`correct_hets`), all three are phased (`phased_hets`). One phase set
  contains a scored heterozygote (`scored_sets`). Align both predicted copies
  once per scored set to minimize the number of reversed sites. The minority
  orientation contributes one `phase_site_errors` count. A singleton provides
  no relative phase information.
- The four true heterozygotes give three `truth_pairs` of consecutive true
  heterozygotes. Only one of those pairs has both endpoints scored in the
  same set (`covered_pairs`). It has no orientation change (`pair_switches`).
- Comparing consecutive **scored** sites in a set gives two `comparisons`
  and one orientation change (`switches`). That switch spans a withheld
  heterozygote. Subtract the direct pair counts to isolate comparisons and
  errors across gaps.
- For every genotype, normalize its three masses and sum the squared
  differences from the three truth indicators. Sum over all cells to get
  `genotype_brier_sum`. The withheld and wrong cells contribute 3/8 and
  18/25, giving 1.095 in total. Divide by five for the mean loss. Perfect
  genotype probabilities can still accompany wrong phase.

Always show coverage with an error fraction. A zero denominator gives an
undefined fraction. Combine complete sample groups or chromosomes by summing
the counts and losses first. Splitting a sample inside a chromosome can hide
switches and change the best alignment. Supply the full truth grid here.
Filtered positions, structurally absent alleles and unknown truth require
separate treatment before using this score.

The calculation uses O(N L) work. It scans each sample in order and keeps
eleven int64 counts and one float64 loss per sample before pooling. For
O(N) scratch, pass aligned, C-contiguous NumPy arrays with int8 alleles,
float64 weights and boolean flags. Read-only arrays work. Other layouts,
types and lists can require O(N L) conversion space. The JSON command loads
its entire input. For large cases, pass groups of complete samples in Python.

The example has five genotypes. This size and smaller use the same scan
directly to avoid compiler startup. Larger inputs require Numba and the
first call can include compilation or a cache load. The command uses one
CPU. In Python, the optional keyword `threads=1` sets the maximum number
of samples processed in parallel. Raise it within the available CPU budget
and Numba thread limit. The previous thread setting is restored on return.

## Generate a cross and evaluate predictions

Use [the two-chromosome experiment](examples/simulator.toml) for a reproducible first run.
It draws three diploid founders, three successive cohorts of 20, 30 and 30 offspring,
and paired reads at 1,000 markers on each 1 Mb chromosome. Mean input depth is 5×.
The [settings guide](haploom-simulation.md) describes templates, unobserved parents,
population histories, structural variation, maps, mixed libraries and observation errors.

For these archive commands use Linux and Python 3.14 with the standard
library's Zstandard support, NumPy, SciPy, Numba, cyvcf2, pysam and threadpoolctl. The
private NPZ files use ZIP method 93 (Zstandard).
Choose new directory names. Use `--cores 1` with a single available CPU.

```sh
bin/haploom simulate docs/examples/simulator.toml --output draw --cores 2
bin/haploom simulation-status draw
bin/haploom inspect draw/observations.bcf --fallback-cm-per-mb 5
bin/haploom copy-simulation draw --output copied
bin/haploom simulate docs/examples/simulator.toml --reuse copied --output reused
```

To write an editable starting design, run `bin/haploom example design` and use
`design/simulation.toml`. Relative paths resolve beside the TOML or to an existing
input under the working directory. If the two paths lead to different
existing files, use an absolute path.
The first command above reports the realized seed, replicate, samples and completed
contigs as JSON. The `inspect` command here explicitly assumes 5 cM/Mb. A working map
is an analysis choice and can differ from the generating map.

| File in the output directory | Purpose |
| --- | --- |
| `observations.bcf`, `observations.bcf.csi` | Indexed public biallelic SNPs with integer REF and ALT depths. Sample names are aliases. Positions are 1-based bp. A zero count is observed data. |
| `inference.toml` and referenced tables | Portable analysis settings and working inputs. Simulation auto filters resolve to off. |
| `truth/manifest.json`, `truth/pedigree.csv` | Private design, seed, source and family identity, alias mapping, pedigrees and file checks. |
| `truth/stocks.npz` for stock designs | Private stock parent indices for each generation, available through `stock_parents(name)` on a verified simulation. |
| `truth/contig_000000.npz` and following records | Private arrays in declared chromosome order, including descent paths, recombination events, biological alleles and recorded sequencing effects. |

For a blind analysis, read only the public variants and working inputs. Open the
private records after producing predictions. The following example exercises the
evaluation interface with a deliberately uninformative prediction. It withholds
every genotype and assigns equal weight to each ALT dosage. The report should
show no called genotypes. This is a check of the evaluation inputs.

```python
import numpy as np
from haploom.genetic_map import load_map
from haploom.simulator import VerifiedSimulation
from haploom.validation import score_observations
from haploom.variants import read_variants

working = load_map(None, fallback_cm_per_mb=5)
x, = read_variants("draw/observations.bcf", genetic_map=working, contigs=["x"], block_sites=1000)
n, sites, _ = x.ad.shape
predictions = dict(calls=np.full((n, sites, 2), -1, dtype=np.int8),
                   genotype_weights=np.ones((n, sites, 3)),
                   phased=np.zeros((n, sites), dtype=bool),
                   breaks=np.zeros((n, sites - 1), dtype=bool))
print(score_observations(x, VerifiedSimulation("draw"), **predictions))
```

For a real evaluation, retain the sample identities, ordered positions, allele
labels and both counts that actually went into the predictions. Combine all
retained sites on one contig before scoring so phase comparisons can span
unobserved sites. `VerifiedSimulation.truth_for(observations)` checks retained
counts against the indexed BCF and projects the original axes. `truth(name)`
returns the full private record. Keep an opened package unchanged. Use one
`with VerifiedSimulation(path) as package:` block per reader for repeated
chromosome queries. This shares one lazy index handle and closes it on exit.
For JSON input use `bin/haploom score predictions.json --simulation draw --target biological`.
Provide `contig`, `samples`, `positions_bp`, `ad` and the four prediction arrays
above, with the conventions in [diploid scoring](#how-accurate-are-these-calls-and-what-was-withheld).
The default biological target precedes outlier injection. The injected target
follows replacement and precedes misreading. Cells missing a primary copy are
excluded from diploid scoring. Missed variants and zero coverage stay in scope.

### Restart, reuse and resources

- To retry an incomplete run, repeat the same command with `--resume`. The input
  design, generating files, code and replicate must agree. The CPU and memory
  grants can change. `seed = "random"` reuses the recorded value on restart.
  Identical source files can move because their roles and contents identify
  them. The sibling `.draw.simulating` holds chromosome checkpoints until
  publication. Leave it in place and use one writer per output. The writer
  locks the original `plan.json` file through publication. The filesystem
  needs coherent file locks across hosts, same-filesystem renames and hard links.
- Copying verifies the package and preserves every chromosome. Explicit
  `--reuse` checks the generating design and available input contents and
  allows new working maps or analysis settings. Use the same `--replicate`
  value as the original draw. A completed package can travel without the
  generating files.
- `--cores` and `--memory-bytes` override the TOML grant. The standalone
  command reserves at least 384 MiB for its runtime, including any larger
  process footprint already present when the grant is created. The [shared budget](../haploom/resources.py)
  controls concurrent preparation, read batches and delivery using estimated
  array sizes and current memory headroom. Actual space also depends on
  random events, source templates and output buffers. Allow for the largest
  chromosome and its simultaneous input, output and worker copies. Dense
  templates are admitted after a bounded file scan. Larger realized
  genealogies can retry with a larger reservation using the same streams.
  Each active
  chromosome has dense sample × site data. The command stages one set of
  checkpoints and builds the final BCF before retiring the checkpoints.
- Short draws use threads. Larger draws with sufficient RAM and writable
  `/dev/shm` use forkserver workers with node-local shared buffers.
  A worker can borrow up to three additional CPU slots to project independent
  sample rows on a long chromosome. Each read batch uses one CPU.
  Workers compress large chromosomes in marker order in separate BGZF chunks.
  One writer commits each chromosome after its truth and all chunks succeed.
  Contig delivery order may vary. The published order follows the design.
  Use a guarded main entry point when starting worker processes from scripts.

In Python, `haploom.simulator.simulate_to_directory(config, directory, ...)` runs
the same workflow. Its optional `progress(contig)` callback runs in the caller
after the checkpoint is durable. To stay in memory, construct an
[`Experiment`](haploom-simulation.md#a-cross-with-two-sequencing-technologies).
Use `cross.draw(name)` or `haploom.drawing.draw_contigs(cross, emit=callback, cpus=2)`.
The callback receives `(contig, observations, truth)`. The array
`observations.ad[sample, site, channel]` orders REF before ALT. Supply
the complete paired objects to `score_observations` after analysis.
Treat arrays as read-only and account separately for retained results.
For independent experiments, [run_replicates](#independent-replicates-on-one-node)
accepts the same plan and draws one new family per replicate ID.

## Simulate a specified cross

The [cross example](examples/cross.json) gives two phased founders, their
two offspring H and S, and a child of H and S. It shows a hidden parent,
a sampled parent, a sampled grandparent with no coverage and a map plateau.
This is a controlled independent-site experiment on one chromosome.
This example uses NumPy and one CPU. Multiple replicates can run independently.

Choose a fresh directory for the example outputs.

```sh
bin/haploom simulate docs/examples/cross.json --truth truth.json > observations.json
```

On success the command exits 0. It writes only the observations to standard
output and creates the requested truth file. Invalid input or a pre-existing
truth path gives exit status 2. Shell redirection opens the observation file
before the command starts. Keep the two paths distinct and use new names.
Use only successful pairs. The truth file is staged in its own directory and
published with an exclusive hard link. The JSON command materializes arrays as lists,
so reserve it for small designs.

```python
import json
from pathlib import Path
from haploom.simulation import simulate_cross

design = json.loads(Path("docs/examples/cross.json").read_text())
observations, truth = simulate_cross(**design)
sample_truth = truth.alleles[truth.observed_rows]
```

The inputs are read only. Use complete data without masked entries. Invalid
designs raise `ValueError`. Identifiers are nonempty strings. Supply rows
as lists or tuples in the following order.

- `seed` identifies the experiment and `replicate` identifies an independent
  draw. Both are nonnegative integers. Use distinct seeds for development,
  calibration and confirmation. `contig` identifies a chromosome.
- `positions_bp` contains L strictly increasing positive 1-based integer
  coordinates in the signed 64-bit range. Supply L−1 finite nonnegative
  `intervals_morgans`. The first marker is genetic position zero. A zero
  interval is a plateau. The experiment covers the supplied span only.
- `founders` maps private individual IDs to phased integer alleles 0 or 1
  with shape L × 2. Each `offspring` row gives a new private ID and two
  distinct earlier parent IDs. The first parent supplies copy 0, the second
  supplies copy 1. Founder order followed by offspring order defines the
  G generated rows. A hidden individual can have multiple descendants.
- Each `observed` row gives a generated ID, a public sample ID and either
  a finite nonnegative mean depth per marker or a list of [physical
  libraries](#simulating-complete-molecules-from-fixed-libraries).
  Both ID columns must be unique.
  Include at least one observed row. Choose aliases and sample order
  independently of the pedigree. Only the public IDs reach observations.
  Depth must be in NumPy's supported Poisson range for int64 counts.
- `error_rate` in [0, 1] gives a symmetric per-base allele error probability.
  This experiment has no mutation, crossover interference or mapping bias.

Distances, depths and probabilities must fit in float64. A positive gap
must advance the cumulative genetic coordinate. Positive depths and error
probabilities must stay positive on conversion, and an error probability
below one must remain below one. The simulator retains a private copy of
the distances.

For each transmission, choose either parental copy with equal probability.
Independent exponential gaps with mean one Morgan generate crossovers.
At each event the transmitted copy toggles, including at a marker hit.
Consequently the probability of changing copies across d Morgans is
(1 − exp(−2d)) / 2. Two events between markers cancel in the copy path.
A parent can pass on an intact chromosome whose own ancestry changes
without adding a new event. Keep founder ancestry, parental copy and allele separate.

For a numeric depth, draw independent Poisson counts at the supplied mean. Conditional on
depth, the ALT count is binomial with probability e, 1/2 or 1−e for 0, 1
or 2 ALT copies, with e the supplied error rate. At a homozygote the
implementation draws errors directly. Zero reads give (0, 0).

For replay use the same Haploom and NumPy versions. The seed, replicate,
contig, private individual ID and event identify a Philox stream via a
128-bit BLAKE2b digest of their JSON tuple. Separate the two parental
slots, depth and allele draws. Scheduling, public names, visibility of
other samples and row order among siblings do not change a
person's draws. For scalar depths, appending markers preserves the prefix
at fixed map and design. Inserting a marker can change later read draws.

Each worker restores the entire initial Philox state when starting an
event stream. For each sample with scalar depth, independent depth and allele
streams advance continuously through successive groups of at most 32,768
markers. The group size limits temporary memory. It never changes the
sampling law. A sample with zero mean depth receives two zero counts
at every marker.

| Result | Contents |
| --- | --- |
| Observations | `contig`, the N public `samples` in requested order, `positions_bp` and integer `ad` of shape N × L × 2 in REF, ALT order. |
| Hidden truth | Generating `intervals_morgans`, private `individuals`, `parents` per offspring, zero-based `observed_rows` in public order and G × L × 2 `alleles` and `origins`. Label 2f + i denotes copy i of founder row f, both zero-based. |
| Hidden meioses | `start_copy` and `crossovers_morgans` by offspring and parental slot, each holding a starting copy or a sorted vector of genetic positions from the first marker. |

The records have separate arrays. Treat the arrays as read only. Only
observations may enter blind inference. Use hidden truth for evaluation.
Each transmitted chromosome is a single sweep through sorted events and
markers. A draw takes O(G L + X) work for X realized crossovers plus the
count draws, with O(G L + X) storage including truth. The origin labels
use the smallest signed NumPy integer width w in bytes that holds every
founder-copy index. For up to 64 diploid founders w is 1. Convert labels
to a wider integer before arithmetic that could exceed their range.
Alleles, origins and int64 read counts occupy 2(1+w) G L + 16 N L bytes.
Allow space for coordinates, IDs, starts, both the individual and packed
event vectors during inheritance, and working arrays. Each active scalar
depth worker uses up to three 256 KiB numerical vectors plus library overhead.
Count each simultaneous replicate separately.

The command uses one CPU. The Python keyword `threads=1` sets a maximum
team size. Raise it within the CPU budget and configured Numba limit.
Individuals whose parents are ready can inherit in parallel. Given the
inherited alleles and sampling parameters, samples can draw read counts
independently. Relatives can share allele patterns through a common
parent, including a hidden parent. For short chromosomes
and many draws, prefer independent replicates to wide teams within one
draw. The four-site example and designs with G L at most 24 run directly.
Larger designs need Numba. The first use can include compilation or
loading cached kernels.

### Simulating complete molecules from fixed libraries

Use [the mixed example](examples/libraries.json) to draw observations and
private truth for one small family. The first sample has paired reads and
120 kb reads at the same time. The other two samples each have one of these
libraries. From the checkout, use fresh output paths and one CPU.

```sh
bin/haploom simulate docs/examples/libraries.json --truth private.json --variants observed.bcf
bin/haploom inspect observed.bcf --fallback-cm-per-mb 1
```

Both commands exit 0 on success. The second reads the three samples and
five sites with a working rate of 1 cM/Mb. It cannot see the generating map,
read lengths or relationships. The BCF is sequential. A reader that
automatically looks for a coordinate index may warn that there is none.

To specify physical sampling, give the third item of an observed row as a
nonempty list of libraries. Python also accepts a tuple. Write each library
as a dictionary containing a nonnegative `depth` and a positive integer
`read_bp`. Optionally supply a positive integer `fragment_bp` for a pair.
Lengths must fit signed 64-bit integers. The following row requests an
expected five observations per site.

```json
["child", "lake-7", [
  {"depth": 2, "read_bp": 150, "fragment_bp": 500},
  {"depth": 3, "read_bp": 120000}
]]
```

A contiguous molecule covers its entire read length. A paired fragment
covers one read length from each end, clipped to the insert. Overlap counts
once. Each molecule draws one of the diploid copies uniformly, including
when a pair skips an intermediate site. Conditional on those copies, each
covered base flips independently with probability `error_rate`. The same
error law applies at heterozygotes and homozygotes. The observation is
aggregated AD. No individual read IDs are stored. The error law describes a
controlled experiment with fixed lengths. It omits read-quality variation,
mapping bias, losses, chimeras and contamination.

**Generating law.** For a library contributing D reads per site across W
distinct sequenced bp per fragment, start positions have independent
Poisson counts with mean D/W at every integer bp. Allow starts before the
first marker so the marginal is stationary. Depth at each site is Poisson
with mean D even at the endpoints. The expected number of molecules shared
by two sites is D times the fraction of sequenced offsets covering both
under their separation. Two sites can share molecules when neither shares
with an intervening marker. Adding a library adds its intensity.

[The implementation](../haploom/molecules.py) groups consecutive starts that hit
the same sites. For a segment with offsets [a, b), marker x is hit by starts
in (x−b, x−a]. Sort the endpoints for all markers. On each interval between
distinct endpoints, the covered sites are constant. Skip empty coverage.
For each copy independently, draw one Poisson count of mean D times the
interval width divided by 2W. Slide the start window of each mate along
the sorted markers. Subtract departing counts and add arriving counts.
Both mates reuse the same draws. Given the resulting per-copy totals,
independent binomial flips at each marker have exactly the same law as
flipping each covered base.

Equal sequenced shapes pool their depths. The stream for each distinct
shape uses its span and mate length, with a single covered segment when
there is no gap. A separate per-sample stream supplies errors. Reordering
libraries or changing public aliases leaves draws unchanged. On a different
marker grid, even an appended marker can split an earlier interval. This
preserves the law on the common sites but can give a different realization.

Total mean and realized marker depths must fit signed int64. Positive
slice means must be representable by the numerical sampler. Very large
means can lose integer resolution through floating-point sampling. Count
capacity alone does not establish accuracy at extreme depth. File output
has its own signed int32 limits.

**Work and memory.** With L markers, one geometry has q = 2L or 4L endpoints
and r < q positive start slices. Per active lane, build one geometry at a
time using O(L log L) work or better and O(L) scratch for the ordered cuts,
ranks, sort workspace and masks. Each sample using that geometry costs O(L)
work. Grouping J declarations for one sample takes at most O(J log J) work
and O(J) storage. The implementation stores the normalized declarations
and groups across all samples. At 64 bits allow 8(q+r) bytes for the active
plan plus up to 24r bytes for means and two-copy counts during sampling.
The plan is released before the separate 16L-byte error array. Include
this scratch, input conversion and compiler costs in the worker estimate
when using the shared budget. No array grows with read length, depth or
the physical span between markers.

### Independent replicates on one node

The [replicate example](examples/replicates.py) counts how often the
donor changes copy among offspring with one REF read at the first site
and one ALT read at the second. The complement is fixed and known.
Only the two integer counts survive each draw. Run from the checkout
with two available CPUs, or use `example(1)` on one CPU.

```sh
python -c 'from docs.examples.replicates import example; print(example(2))'
```

Use `haploom.replicates.run_replicates(design, replicates, *, analyze,
score, emit, cpus, memory_bytes, worker_bytes, timeout_s, batch_size=1, budget=None)`.
Pass an `Experiment` for a multi-contig family, or the fixed argument dictionary
for `simulate_cross` without `replicate` and `threads` for a control. For an
`Experiment`, score each chromosome independently and receive a dictionary
of chromosome summaries per ID. Keep the design unchanged until the call returns.
The second argument can be a single-pass iterable of nonnegative integer
IDs. Each occurrence requests one draw. Repeating an ID under the same
design replays the same experiment and adds no independent evidence.

1. `analyze(observations)` receives only the public record.
2. `score(estimate, truth)` uses the analysis result and the private record
   in that worker. Return a compact, picklable summary. Use deterministic
   functions defined at module scope in an importable module.
3. The caller runs `emit(replicate, summary)` synchronously in unspecified
   order. Key outputs by ID and reduce them deterministically. The return
   value is the count emitted after the entire sweep succeeds.

Give each worker one CPU and a measured byte allowance. The number of
slots is at most the smaller of `cpus` and `memory_bytes // worker_bytes`.
An optional [shared budget](#sharing-a-node-between-simulation-and-painting)
can reduce this further.
Reserve the caller, its inputs, the shared buffers and any saved output
separately. Include interpreter and library costs, private copies, the
draw arrays above, random event counts, callback scratch and batched
summaries in `worker_bytes`. A reservation below the fixed returned
arrays or above the available budget raises `MemoryError`. Reservations
limit admission. They cannot enforce a ceiling on realized memory.
The example allows 256 MiB per worker for a tiny design. If a native
genealogy exceeds the complete per-worker allowance, the exception
identifies the replicate and chromosome. Keep already delivered
results and use the same seed with a larger `worker_bytes` grant for
the draws still to be delivered. No partial chromosome set is emitted.

One slot runs inline. For multiple slots use Python 3.11 or later on
Linux with the forkserver start method. Protect the entry point of a script with
`if __name__ == "__main__"`. Set numerical libraries to one thread before
import and keep callbacks single-threaded. Contiguous NumPy inputs can
share read-only buffers across workers. Budget separately for lists,
other layouts, metadata and worker-local conversions. A compiled workload
benefits from loading its compatible serial kernels in the forkserver
before starting workers. Control such preloading in the launching program.

Each slot takes up to `batch_size` IDs at a time. Larger batches amortize
communication on short draws and increase the delay before results arrive.
With fixed grants, batch size, design, and bounded callbacks, work grows
linearly with the number of draws. Live result storage depends on slots
and batch size. Keep the input iterator and output collector bounded too.

Use a positive `timeout_s` for waiting on silent worker batches and for
worker shutdown. An abort allows the same interval to reap the workers
after stopping them. Check any cleanup notes on the original error before
retrying. The timeout cannot interrupt inline work, process startup, transfer,
the ID source or the caller's `emit`. A worker error or timeout stops the
sweep and terminates its remaining workers. Earlier emissions persist.
The caller decides which IDs to retry. A partial set of results may favor
faster draws. Use the full planned set for statistical conclusions.

## Genetic map distances

Use the same map calculation to supply adjacent `intervals_morgans` for
transmission and simulation. For an experiment about a mistaken working
map, keep the generating and working inputs distinct.

```sh
bin/haploom map docs/examples/markers.json --map-file docs/examples/knots.tsv
```

The [marker grid](examples/markers.json) spans 9 Mb. The [supplied
knots](examples/knots.tsv) cover 7 Mb and rise by 16 cM. The remaining
2 Mb at 2.5 cM/Mb add 5 cM. Total genetic distance is therefore 0.21
Morgans. Two gaps inside the plateau contribute exactly zero. Without
a map file the configured rate covers the entire span (0.225 M).

```sh
bin/haploom map docs/examples/markers.json
```

Success gives JSON and exit status 0. Invalid data give exit status 2.

```python
from haploom.genetic_map import load_map

maps = load_map("docs/examples/knots.tsv", fallback_cm_per_mb=2.5)
gaps = maps.project("chr1", [200000, 2000000, 6000000, 9200000])
print(gaps.intervals_morgans, gaps.fallback_bp)
```

Load once. Supply a path, a dictionary of exact chromosome names to
single-chromosome paths, or `None`. The explicit fallback rate is finite
and nonnegative. It applies only outside the first and last supplied
knots and on contigs without a map. Match contig names exactly. A typo
in the requested name can put a whole chromosome on the fallback rate.
Check `fallback_bp` to see the physical length affected in each gap.

Files are whitespace-delimited text. Blank lines and lines beginning with
`#` are ignored. Headers are case insensitive. Keep each chromosome's
knots in strictly increasing integer bp order, with at least two knots.
A knot at bp 0 is allowed. Finite cumulative coordinates in **cM** may
start at any origin and must never decrease. An entirely flat chromosome
raises a warning and keeps zero distance inside its knots.

| Format | Columns |
| --- | --- |
| Combined | Header `chromosome position_bp map_cm` |
| PLINK | No header. Chromosome, marker ID, cumulative cM, bp. Convert files in Morgans to cM before loading. |
| SHAPEIT | Use the Python dictionary to assign the name. Headers `position COMBINED_rate(cM/Mb) Genetic_Map(cM)`, `position Rate(cM/Mb) Map(cM)` or `physical_bp rate_cM/Mb cumulative_cM`. The local rate must be finite and nonnegative. The cumulative column determines the distances. |

Project L strictly increasing positive marker bp positions within signed
64-bit range. One marker gives empty results. Supply complete vectors.
Inputs are read only. `ValueError` signals bad data. Both returned arrays
have length L−1 in marker order, float64 Morgans and int64 uncovered bp.

Each gap integrates a piecewise constant rate. Subtract adjacent decimal
cM values in a private 34-digit context before converting to binary64.
Within a segment multiply its rise by the fraction of its width covered,
taking physical differences in integer bp. Add complete rises directly.
This avoids subtracting large rounded coordinates or rounding a tiny rate
per bp before applying it to a wide interval.

A positive rate must allow a positive one-bp distance in binary64.
At the smallest subnormal output distances, rounding each gap separately
can change the total when a marker is inserted. For example, a true
3×10⁻³²⁴ M and twice that distance both round to about 4.94×10⁻³²⁴ M.
Transmission uses local distances directly. Simulation accumulates event
coordinates and raises `ValueError` if a positive gap cannot advance that
coordinate, for example 1 M followed by 6×10⁻¹⁷ M.

For large mapped grids, `maps.project(contig, bp, threads=8)` requests
at most eight threads. The default is one. Stay within the available
Numba thread budget. The scan assigns consecutive gaps to each worker
and uses fewer workers for short vectors. Allow for compilation or a
cache load on first use. Tiny examples run directly in Python.

For M knots, loading takes O(M) work at fixed field width. The loaded
arrays occupy 16M−8 logical bytes per mapped contig. NumPy views share
the growing integer and double buffers. Allow for capacity growth, curve
metadata and validation slices of up to 65,536 gaps. Managed runs scan
the input first to reserve memory. They count repeated runs of extra
scaffolds outside the requested set separately, which can overestimate
memory on an interleaved file. With P active threads and V knots crossed,
projection costs O(L + V + P log(M+1)) work for the
ordered grid. Even two markers can span the whole map. A projection returns
16(L−1) bytes and can use an additional O(L) for input conversion.
Map-free work is O(L). Project once per grid and reuse the result.

## Conditional ancestry on a supplied panel

Which founder rows are consistent with a diploid observation at a marker?
Use `paint` when complete panel rows, their relative weights, the copying
rate and genotype evidence are given. This is a controlled calculation.
It does not discover founders, fit error rates, assign parents or resolve
which of two exchangeable copies came from a particular parent.
The [local discovery workflow](haploom-discovery.md) can return several
competing row sets. Connecting their labels across blocks and propagating
their uncertainty into chromosome-wide ancestry remain open.

```sh
bin/haploom paint docs/examples/paint.json
```

In [the example](examples/paint.json), one row carries REF throughout and
one carries ALT throughout. Evidence forces REF/REF on the left and
ALT/ALT on the right. The middle site is unobserved. A copy redraws in
the first gap with prior probability 0.2 and in the second with probability
0.5. Either event makes its final row an independent uniform draw. Its
probability of starting on REF and ending on ALT is therefore
0.5 × 0.6 × 0.5 = 0.15. For two independent copies the likelihood is 0.0225.

After conditioning, a single copy has probability 1/4 of carrying ALT at
the middle marker. The middle dosage probabilities are (9, 6, 1)/16.
The probabilities that a given copy redrew in the two gaps are 1/3 and
5/6. Both events can occur. Even an unchanged label can have been redrawn.

```python
import numpy as np
from haploom.ancestry import paint

likelihoods = [[[1, 0, 0], [1, 1, 1], [0, 0, 1]]]
with np.errstate(divide="ignore"):
    logs = np.log(likelihoods)

result = paint([[0, 0, 0], [1, 1, 1]], [np.log(1.25), np.log(2)],
               logs, [1, 1], 1, sites=[1])
print(result.genotype_probability[0, 1])
```

### Inputs and outputs

The command takes JSON with all six example fields. Use nonnegative
linear `likelihoods`, with zero excluding a dosage. The Python function
takes **natural logs** as its third argument, `log_likelihoods`. It accepts
negative infinity for excluded dosages. The other inputs are the same.
The command exits 0 with JSON on success and 2 for invalid data. Use the
Python API for large arrays. The command expands them as JSON.

| Argument | Meaning |
| --- | --- |
| `panel` | K × L complete binary founder rows in marker order. Each column uses the same REF/ALT encoding as its evidence. |
| `intervals_morgans` | L−1 nonnegative distances from the working map. A zero enforces the same pair across that interval. |
| `log_likelihoods` | N × L × 3 per-sample site log likelihoods for 0, 1 or 2 ALT copies. Three zeros give no information. These must be likelihoods conditional on genotype. |
| `weights` | K positive relative masses for founder rows. They determine both the initial and the redraw law. |
| `rate_per_morgan` | Supplied nonnegative Poisson redraw rate per Morgan, common to both copies. |
| `sites` | Q strictly increasing zero-based marker indices where the caller wants the joint pair distribution. In Python this keyword defaults to no queries. |

K, N and L must be positive. Inputs are read only. Use complete arrays
without masks. The Python keyword `threads=1` limits the active sample
team. Stay within the configured Numba and CPU budgets. Invalid or
impossible observations raise `ValueError` for the call. No assay result
or hard label is substituted.

| Returned field | Meaning |
| --- | --- |
| `log_likelihood` | N conditional log evidences on the supplied scale. A constant added to every genotype log likelihood at one marker shifts this evidence by that constant. |
| `genotype_probability` | N × L × 3 posterior probabilities of ALT dosage. These sum joint pair probabilities, preserving dependence between copies. |
| `redraw_probability` | N × (L−1) conditional probabilities that one designated copy redrew at least once. Either copy has this marginal. |
| `pair_probability` | N × Q × K × K ordered row probabilities. The matrix at a query is symmetric and sums to one. For distinct rows add both orders for the unordered probability. |

### Conditional copying law

Let π be the normalized weights. Start two independent copies with law π.
Across d Morgans each copy keeps its previous row with probability
a = exp(−r d). With probability q = 1−a it draws from π, including the
previous row. At a marker, a pair emits the sum of the two binary alleles.
The supplied evidence factors over markers given the paths. Shared reads
or correlated errors can violate this assumption. The calculation is
per sample and gives no joint inference over relatives.

For two equally weighted rows and r = 2, the probability of changing rows
is q/2, the odd-count probability for one meiosis. A redraw in the general
model has no such crossover interpretation. A segment on which rows
agree cannot by itself identify their continuations. Duplicate a row and
split its mass while preserving the sum, and the genotype law and the
merged label law are unchanged. Adding an equally weighted row without
splitting the original mass changes the model.

The transition is reversible under π. Express forward and backward
messages as densities against π × π, normalized to have stationary mean
one. Both directions use the same prediction. For a symmetric message F,
write fᵢ = Σⱼ πⱼ Fᵢⱼ. The predicted density at (i,j) is

```text
a² Fᵢⱼ + a q (fᵢ + fⱼ) + q².
```

Multiply by the evidence and normalize. Accumulate the forward
normalizers for the log likelihood. Smoothing combines the forward
message through a marker with the reverse prediction from markers
strictly after it. For adjacent normalized messages F and H on opposite
sides of a gap, let h be the marginal density of H. The four contributions
to the marginal likelihood are

```text
neither copy redraws        U = a² Σᵢⱼ πᵢ πⱼ Fᵢⱼ Hᵢⱼ
only copy one redraws       V = a q Σᵢ πᵢ fᵢ hᵢ
only copy two redraws       V
both copies redraw          W = q²
```

The reported event probability is (V+W)/(U+2V+W). It includes redraws
back to the previous label. It differs from a row change or a breakpoint
in a single most likely path.

### Numerical range and cost

A tract comprises consecutive markers between positive redraw
opportunities. Every pair stays fixed inside the tract. Let A, Q₀ and P
be the largest negative logs of retention, positive redraw and normalized
row weight respectively, taking the first two as zero without edges.
Let D bound the sum of finite log-likelihood spreads in one tract.
A normalized density is at most exp(2P). Prediction gives a floor
exp(−2Q₀), so every positive conditioned density is at least
exp(−2Q₀−D), and its positive row marginals at least
exp(−2Q₀−D−P). The single-copy contribution V therefore has negative
log at most A+5Q₀+3P+2D when nonzero. The corresponding bound for U
is 2A+4Q₀+2P+2D.

For ordinary scaled arithmetic the implementation allows up to another
4P for normalization, using the conservative bound 2A+5Q₀+7P+2D.
It requires all these magnitudes to fit above twice the smallest normal
binary64 value. Otherwise it evaluates the same update in logs, including
event probabilities adjacent to that tract. Only strictly positive
predictions cross representations. The natural log of retention is −rd
even when the redraw probability rounds to one. No minimum switch
probability is added.

Likelihoods, intermediate log sums and contrasts must fit in binary64.
An extreme unrepresentable contrast can raise an error even if the final
posterior would fit. The calculation keeps small residuals when combining
large log offsets. It sums genotype mass before rounding individual pair
probabilities. At the smallest output magnitudes an individual probability
can round to zero even when the aggregate is representable.

A call takes O(N L K²) work. For B tracts the forward sweep saves about
√B boundary messages per active sample, then replays each intervening
message once while moving backward. Per active worker allow
O(K² √B + L) scratch, in addition to shared panel and map, data and
input conversions. The returned arrays use 8N(4L + QK²) bytes. Query
only the sites needed. At N = 2,500, each requested marker adds 8 MB at
K = 20, or 18 MB in a K = 30 stress test. Large calls use compiled kernels and can incur compilation
or cache load on first use. Independent samples can be processed in
separate batches without changing the model.

### Sharing a node between simulation and painting

A caller running replicate simulations and painting supplied chromosome
panels at the same time can use one [NodeBudget](../haploom/resources.py).
Pass the same object to both calls in one Python process. The two calls
can be launched from separate threads. They share resources only. The
painting in this example receives an explicit panel and neutral evidence.
No simulation truth enters it.

Run from the checkout on Linux with two available CPUs and a 1 GiB grant.
Limit BLAS, OpenMP, Numba and other numerical teams to one thread before
importing them, including in the forkserver. Run scripts under a main guard.
The following example can also run as the body of a Python command.

```python
from concurrent.futures import ThreadPoolExecutor

from docs.examples.replicates import example
from haploom.execution import paint_chromosomes
from haploom.resources import NodeBudget

node = NodeBudget(cpus=2, memory_bytes=1024 << 20, resident_bytes=384 << 20)
inputs = dict(panel=[[0, 0], [1, 1]], weights=[1, 1],
              intervals_morgans=[0], rate_per_morgan=1,
              log_likelihoods=[[[0, 0, 0], [0, 0, 0]]] * 3)
rows = {}

def receive(name, first, result):
    rows[first] = result.genotype_probability[:, 0].tolist()

with ThreadPoolExecutor(1) as caller:
    draws = caller.submit(example, 2, budget=node)
    painted = paint_chromosomes(
        {"m": inputs}, emit=receive, cpus=2, batch_size=1,
        workspace_bytes=1 << 20, timeout_s=30, budget=node,
    )
    print(draws.result(timeout=60), painted, sorted(rows))
print(node.snapshot())
```

A successful run completes 4,096 draws, paints three rows and reports
indices 0, 1 and 2. The dosage probabilities at the first site are
(0.25, 0.5, 0.25). After both calls finish the snapshot has zero CPUs and
zero active bytes, with the resident reserve still included.
The same `budget` argument works with `paint_to_directory`.

**Plan one grant.** Set `cpus` within the CPU allocation and current
affinity. Set `memory_bytes` to the combined limit in bytes. The local
limits on each call can reduce its share. Without a shared object each
call manages its own grant. Keep unrelated work outside these limits
when apportioning a node. This controller does not coordinate separate
applications or constrain arbitrary callback code.

- Include caller and forkserver runtimes, resident inputs and conversions,
  shared buffers, validation and writer scratch, retained results,
  compilation and a safety margin in `resident_bytes`. Estimate their
  simultaneous peak. The default allows for the entire reserve still to
  be allocated. Set `pending_bytes` to a smaller upper bound on its
  remaining growth only when part is already resident. This value applies
  throughout the call. Underestimating growth risks running out of RAM.
  Overestimating it can leave cores idle.
- Count each live simulation process separately in `worker_bytes`, including
  interpreter, private inputs, possible compiler work, calculation, transfer
  and delivery. An idle process holds its memory allowance until exit.
  Idle workers can be retired to let a blocked caller run. A request that
  cannot fit the static plan raises `MemoryError`.
- A painting thread reserves the numerical workspace described below
  until its answer is consumed. Full and short batches can finish in any
  order. Verification of completed checkpoint files shares the CPU limit.
  A single CPU executes the numerical work inline.
- Before admission, the budget checks Linux available physical memory and
  visible memory cgroup limits, allowing for clean inactive file cache.
  The optional `available_bytes()` on the node returns a further limit on
  spare bytes for new work after allowing for the resident reserve. Keep
  it fast. A separate painting callback can constrain that call further.
  The controller charges possible spikes from all active work against
  measured headroom. If pressure rises, admitted work can finish while new
  work waits or takes a smaller ready batch. Reservations can count pages
  already present in the reading. Observed RAM can exceed an inaccurate
  estimate or a limit reduced after admission.

Use `snapshot()` to inspect outstanding CPU slots, total planned bytes
including the resident reserve, possible active allocation spikes and the
last measured headroom before subtracting active spikes. These are
admission values. Measure utilization and actual peak memory separately.
Bound silent workers and blocked admissions with `timeout_s`. Inspect any
completed products before retrying a failed call. Discard the process
after an unsuccessful worker shutdown.

### Sharing CPUs across chromosomes

Use [paint_chromosomes](../haploom/execution.py) when several supplied
panels and their observations fit in memory together. Each batch takes
consecutive samples through an entire chromosome. A free CPU can start
another batch on any remaining chromosome. The copying model and marker
order stay the same. No chromosome supplies evidence for another.

```python
import numpy as np
from haploom.execution import paint_chromosomes

panel = [[0, 0], [1, 1]]
trial = dict(panel=panel, weights=[1, 3], log_likelihoods=np.zeros((3, 2, 3)),
             intervals_morgans=[0], rate_per_morgan=1, sites=[1])
chromosomes = {"left": trial, "right": dict(trial, intervals_morgans=[np.log(2)])}
redraw = {name: np.empty(3) for name in chromosomes}

def receive(name, first, result):
    values = result.redraw_probability[:, 0]
    redraw[name][first:first + len(values)] = values

rows = paint_chromosomes(
    chromosomes, emit=receive, cpus=1, batch_size=2, workspace_bytes=1 << 20,
    available_bytes=lambda: 1 << 20, timeout_s=30,
)
print(rows, redraw)
```

This isolated example sets aside 1 MiB for active calculations. Its six
sample rows have redraw probability zero on the left and 1/2 on the right.
Use the same Python inputs as `paint`, omitting `threads`. Supply a positive
integer CPU grant within your affinity. With one CPU, calculation and
delivery run inline. Otherwise worker threads share the validated arrays
and run single-threaded kernels. The caller waits at a full grant. Keep
other numerical pools inside the same CPU allowance. Allow for compilation
on first use.

Keep the mapping and inputs unchanged throughout the call. The synchronous
`emit(name, first, result)` runs on the caller's thread. Each result has the
same axes as above, with at most `batch_size` samples starting at zero-based
`first`. Delivery order can vary. A successful call covers each row once
and returns the number of rows across the mapping. Key any further
reduction by chromosome and original sample index.

Optionally pass `available_bytes` as a function returning current spare bytes after a
safety margin, taking account of other users, host pressure and job limits.
The scheduler checks both this reading and `workspace_bytes` before each
group of admissions. It reserves the full scratch and result payload of
each outstanding batch through delivery. This can count some resident
pages twice. When space is scarce, smaller batches that fit can proceed.
For b samples allow 8b(4L + QK²) bytes plus the larger of b and
B + 8[(h + w + 3)K(K + 1) + 4L] bytes, where w = ⌊√B⌋ and h = ⌈B/w⌉.

Budget resident inputs for every supplied chromosome separately, including
conversion copies, validation temporaries, compiler, thread and allocator
overhead and any products kept by the caller. A contiguous aligned writable
float64 likelihood array can be shared directly. Present only the group of
chromosomes that fits. Keep the batch cap small enough for the largest
individual batch. Work sums over chromosomes. Each batch has one cursor
advance and at most one wait in a group of equal byte size. Managing a
blocked size costs at most logarithmic work in the number of distinct
blocked sizes. With fixed dimensions per contig this gives linear work
in the number of contigs.

Invalid grants or data raise `ValueError`. A batch exceeding the workspace
raises `MemoryError` before delivery. Worker and callback exceptions propagate.
On failure any subset of earlier results may already have reached the caller.
Discard incomplete output or account for those keys before retrying.
`timeout_s` bounds stalled admission, worker replies and shutdown separately.
Input preparation, inline computation and callbacks are synchronous and
must finish on their own. A native call cannot be interrupted safely. If
shutdown reports a worker still active, end that process before reusing
its allocation or inputs.

### Saving and resuming a chromosome

To keep each completed sample range across an interruption, use a
dedicated directory and [paint_to_directory](../haploom/checkpoints.py).
The following example runs on a little-endian Linux host. Running it
again with the same inputs calculates zero new rows.

```python
import numpy as np
from haploom.checkpoints import paint_to_directory, painting_status, read_painting

inputs = {"LG/1": dict(
    panel=[[0, 0], [1, 1]], weights=[1, 3], intervals_morgans=[0],
    rate_per_morgan=1, log_likelihoods=np.zeros((3, 2, 3)), sites=[1],
)}
directory = "example-painting"
written = paint_to_directory(
    inputs, directory, cpus=1, batch_size=2, workspace_bytes=1 << 20,
    available_bytes=lambda: 1 << 20, timeout_s=30,
)
print(written, painting_status(directory, "LG/1"))
for first, result in read_painting(directory, "LG/1"):
    print(first, result.genotype_probability[:, 1])
```

The three rows here all give dosage probabilities (1, 6, 9)/16.
`paint_to_directory` takes the same chromosome mapping and grants as
`paint_chromosomes`. Each nonempty string name identifies a separate file.
A successful call returns counts of **newly calculated sample rows** by name.
Restart with the same directory. You may supply a subset of the names,
add chromosomes or change grants and batch size. Only unpublished ranges
need computation. A changed sample, even an unfinished one, invalidates the
whole chromosome's input identity. Use a fresh directory for changed data.

Reuse requires the same format and model version, exact name, dimensions,
panel, binary64 likelihoods, weights, intervals, rate and query indices.
Matching uses ordered values after type conversion. A different array layout
is fine. Rescaling weights, changing signed zeros or permuting samples can
prevent reuse. Keep the original mapping between row and sample, marker and
position, and allele and label. Those external identifiers are absent from
the numerical input. File names use a digest of the exact chromosome name.
Access products by name through the functions above.

`painting_status` gives a fresh boolean vector of length N from the
publication markers and structural checks. True rows may have gaps.
`read_painting` yields pairs of zero-based first row and `Ancestry` in
increasing sample order. It rejects incomplete output before delivery
unless you pass `partial=True`. Each reader sees the markers it observed
at the start. A later call can see more progress. Status skips payloads.
Reading and resuming verify published data checksums. Exhaust the iterator
before accepting the result. Missing files raise `FileNotFoundError`.
Mismatches, damaged checked data and incomplete default reads raise
`ValueError`. Filesystem errors propagate.

Use a filesystem supporting coherent advisory locks, same-directory
rename and durable file and directory sync. Keep the empty `.haploom.lock`
in this directory across calls. Each writer takes an exclusive lock on
this file by default. A conflicting writer raises `BlockingIOError`.
With `cooperative=True` on all writers, the file lock is shared and
Linux open file description locks protect individual sample ranges. The filesystem
must provide coherent advisory and range locking across hosts. Each writer
can continue elsewhere while a peer owns a range and returns the count
of rows it wrote itself. A timeout never transfers a live claim. Each writer
flushes data and descriptors before writing one marker per finished batch.
Batches already waiting can share flushes. A stop between two markers can
publish just one of the two ranges. A restart verifies the visible ranges
and can overwrite only the unfinished parts. File operations and preparation
are synchronous. As in the in-memory call, `timeout_s` governs admission
and worker waits.

A complete file takes 108 + 17N bytes plus the four arrays' 8N(4L + QK²)
bytes. Initialization may leave one provisional header file per interrupted
chromosome. Allow space for the whole result. A clean writer adds 17 bytes
of metadata updates per sample and writes each result once. A restart reads
all published bytes once for validation. Plan for resident inputs, O(N)
metadata per chromosome and up to 1 MiB of validation scratch per file
being checked, up to the CPU grant. A reader additionally holds a saved
batch at its **original** size, even if a later restart used a smaller
grant. Releasing batches as you go bounds reader memory.

## Inspect observed allele depths with a working map

Use the [cross design](examples/cross.json) and a [different working
map](examples/cross-map.tsv). Use the [Linux Python 3.14 archive
environment](#generate-a-cross-and-evaluate-predictions), including
Zstandard and threadpoolctl. Run from the checkout with one CPU and
fresh output names. Reserve a writable Numba cache for reuse across
processes on the same CPU type.

```sh
bin/haploom simulate docs/examples/cross.json --truth hidden.json --variants observed.bcf
bin/haploom inspect observed.bcf --map-file docs/examples/cross-map.tsv --fallback-cm-per-mb 2.5
```

Use `observed.vcf` in both commands for text. The simulation command above
writes the two named files and leaves standard output empty. Both
commands exit 0 on success. An input error or occupied destination gives
status 2. The files are staged beside their destinations and published
individually by hard link, with no replacement. Use a filesystem supporting
hard links and a distinct new name for each output. A publication failure
can leave one complete file. Use the pair only after success.

The inspection command reads the observation file and the working map.
It reports three public samples in header order and four SNPs on chr1.
From 10 to 20 bp the map rises by 1 cM. It stays flat to 250 bp and
rises another 2 cM by 750 bp. The last 500 bp at 2.5 cM/Mb add 0.00125 cM.
The summary therefore gives **0.0300125 Morgans**, one zero interval and
500 uncovered bp. The generating distances remain in the hidden file.
Omit the map file option to apply the required fallback rate throughout.
To restrict a file to particular contigs, put one list such as
`--contigs chr1 chr2` after the input. Streaming output follows file order.
To visit whole contigs in request order, use `--indexed` with a current
matching CSI or Tabix index. For an input of uncertain index history,
[run an external study](haploom-execution.md#use-a-file-and-a-working-map)
to create a private indexed copy.

The JSON has `samples`, a `contigs` object and a `dropped` object keyed
by exact name. The latter counts other records under `not_snp`, records
with multiple alternatives under `multiallelic`, and every excluded SNP
copy at a repeated eligible position under `duplicate`. Per contig,
`sites` counts retained positions. The three disjoint counts `missing_pairs`,
`partial_pairs` and `zero_pairs` count sample-site pairs with both depths
absent, exactly one absent, and both present and zero, respectively. All
remaining pairs are complete with positive depth. `span_morgans` sums the
working distances between retained sites, `zero_intervals` counts exact
zeros and `fallback_bp` counts uncovered bases in those intervals. A zero
fallback rate can also give zero intervals. Check physical coverage before
interpreting a zero as an observed plateau.

### Python interface

```python
from haploom.genetic_map import load_map
from haploom.variants import read_variants

working = load_map("docs/examples/cross-map.tsv", fallback_cm_per_mb=2.5)
n_sites = 0
for block in read_variants("observed.bcf", genetic_map=working, block_sites=2):
    n_sites += len(block.positions_bp)
print(n_sites)
```

In Python, `indexed=True` requests whole contigs in the order given by
`contigs`, defaulting to header order. Alternatively, supply
`intervals={"chr1": (10, 250)}` instead of `contigs` to request an
indexed region. Both endpoints are inclusive. A record belongs to the
region containing its start, even if a longer allele overlaps a cut.
Each separate interval starts its own distance axis. Within an iterator,
later blocks retain the gap to the preceding block. Supply an empty
dictionary as `drops=` to obtain disjoint exclusion counts after the
iteration finishes. Both VCF access modes use one checked sample decoder.
BCF supplies native records. A direct indexed query requires conforming
input and a matching index. A slice cannot validate records omitted by the
index. The managed import builds its own index.

The [reader](../haploom/variants.py) streams sorted local seekable VCF or
BCF files without an index by default. Use a complete header declaring the contigs,
unique nonempty sample names and integer FORMAT/AD. Group records by contig
with increasing 1-based positions, allowing equal positions. Use positive
decimal POS values without zero padding. Tabix can interpret `010` as
octal 8. Haploom rejects ambiguous padded values at or above decimal 8.
For each selected contig, retain records with a single ALT and two distinct single
A/C/G/T bases, ignoring case. Validate their depths, then discard all
eligible records at a position with more than one eligible SNP. An indel
sharing a position with one such SNP leaves that SNP eligible. No filter
on QUAL or FILTER applies. Genotype, pedigree, cohort and depth annotations
provide no substitute for allele counts. The reader performs no biological QC.

Each block owns its storage or a view into owned storage that remains
valid after iteration advances. Treat the arrays as read only.

| Field | Interpretation |
| --- | --- |
| `contig`, `samples` | One exact contig name and a tuple of N sample identifiers in file order. |
| `positions_bp`, `ref`, `alt` | T positive int64 positions and two uppercase strings in site order, with T at most `block_sites` (default 256). |
| `ad` | Signed int32 array N × T × 2 in REF, ALT order. Keep −1 for each absent component. Widen before adding counts. |
| `previous_bp` | Last retained bp of the preceding block on this contig, or `None` at its start. |
| `intervals_morgans`, `fallback_bp` | Working float64 distances and int64 uncovered lengths. The first block has T−1 entries. Later blocks have T, beginning with the gap from `previous_bp`. |

A missing AD field or whole-cell dot gives two absent components.
An explicit `7,.` gives (7, −1). An observed `7,0` gives (7, 0).
Never substitute zero for unknown depth or pass −1 into a count likelihood.
The reader imposes no likelihood for partially observed pairs. Site counts
alone cannot reveal whether two markers were observed on the same read.

Exhaust the iterator before publishing results. At least one SNP must
survive overall and on each explicitly requested contig. If a map is
supplied, at least one retained contig must match it. These checks can
fail after earlier blocks were yielded. Invalid decoded data raise
`ValueError`. Filesystem errors can raise `OSError`. The reader checks the
final newline of plain text and the end marker of standard BGZF files.
A text file shortened exactly between records may still look complete.
Use nonnegative counts in the signed int32 range. The checked VCF
decoder rejects surplus or missing sample columns and overflow in the
depths of eligible SNPs. Preserve the original text when auditing a file
that has already been converted. No reader can restore counts lost before
the file reached it.

Use `write_variants(path, observations)` with the public result of
`simulate_cross`. It writes a single new [VCF 4.2](https://samtools.github.io/hts-specs/VCFv4.2.pdf)
or BCF file with synthetic SNP letters and AD only. The labels use a
reproducible [marker stream](haploom-simulation.md#observation-labels-and-private-records).
The writer requires
positive positions and nonnegative depth components at most 2,147,483,647,
printable identifiers without whitespace, and contig names in the
[portable sequence-name set](https://samtools.github.io/hts-specs/VCFv4.3.pdf#page=7)
with no colon, equals sign or leading hash. The simulator alone accepts a
wider range of names and coordinates.

### Cost

The ordered decoder reads one file at a time. Independent files can run
concurrently. A compiled loop validates each row across samples. Its
first call can include compilation or a cache load, which can dominate
small examples. The site-major buffer gives contiguous sample pairs per
site and a transposed view for the API. One tile of width W needs 8NW
bytes for depths, or 20.48 MB at N = 10,000 and W = 256. Allow for a
second tile during replacement, a copied short tail, reader and header
storage, the working map, and any arrays retained by the caller.
Inspection retains a summary per contig and only tile-sized depth masks.

For a declared file, charge the input bytes and O(N) count work per
eligible record, including duplicates. For L retained sites and M knots
on one contig, projection over B consecutive blocks costs
O(L + M + B log(M+1)) including the bridges. Each block starts with a
binary search on mapped contigs. The gaps cross disjoint spans.
Sum these costs over contigs, adding one header and one map load. Writing
the simulated counts takes O(NL) work plus formatting and compression,
with one row of scratch in addition to the resident simulation.
