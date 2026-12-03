# The error budget of a released call

A call is released (to the user, or to a later stage) when the posterior probability that it is right is at least
1 - `RELEASE_ERROR`; otherwise it is withheld (missing), with the exceptions named below. One declared number serves
every stage:
`RELEASE_ERROR = 0.001`, a budget of 0.1 % per released call ([science/shared/parameters.py](../../haplotype_reconstruction/science/shared/parameters.py)).
- **Probability thresholds** are `RELEASE_POSTERIOR = 0.999`.
- **Log-odds thresholds** (a call against its alternative) are `RELEASE_LOG_ODDS = ln(999) = 6.907` nats.

A threshold on a posterior means what it says only where the posterior is calibrated. Each stage's posterior is
therefore tested against known truth where it acts (simulated designs). The table below records, for each former level:
- the budget, where the posterior's error is traced to a source and the release follows the rule;
- removal, where no calibrated posterior exists;
- a kept level, where withholding uncertain calls harms the later stage that reads them, until that stage reads
  posteriors (named below as exceptions, with the evidence);
- a reclassification, where the number is not a release threshold (a numerical tolerance, a model choice, an
  identification rule).

<a id="rel01"></a>
## rel01 One budget for every release

| Release | Former ad hoc level | Rule |
|---|---|---|
| Family phase: genotype; ordered heterozygote and meiosis chain; phase-set continuation; junction pin | 0.9; 0.99; 0.999; 10 nats | `RELEASE_POSTERIOR` for the genotype and the ordered heterozygote; the same level for the set continuation and `RELEASE_LOG_ODDS` for the pin, which are decision statistics (a median of site orientation certainties; a profiled read contrast), not calibrated probabilities that a whole set or a pin is right |
| Founder refit: an allele it decides (a called cell with a class prior, or a fill) | released as decided | released when its posterior log odds (the class prior, or flat for a fill, plus the carriers' reads) reach `RELEASE_LOG_ODDS`, decided on the final column, else unknown (counted with the ambiguous alleles). A call with one scoring carrier (or none) keeps its upstream call: the refit cannot identify it |
| Founder site posterior: multimodal abstention | second optimum within 20 nats | within `RELEASE_LOG_ODDS` |
| Assembly completion fills (cavity fill 0.99 with 2 supporters, occupancy gate, boundary links) | released | removed: the fill posterior was not calibrated ([u03](assembly.md#u03)) |
| Read-model choice | 2 standard errors of the held-out gain | the larger held-out log likelihood (not a release: [ec21](evidence.md#ec21)) |
| Founder site posterior: certainty of a founder fixed at the mode | 20 nats | unchanged: a numerical tolerance, not a release (a fixed founder's marginal error is at most about 2e-9 per flip) |
| Founder refit: two favouring carriers for a change | 2 | unchanged, not a release: an identification rule (with one carrier a wrong allele and a sample that does not carry the row are the same observation) |
| Painting: a sample's unordered label pair in a bin (0.9) | | unchanged: the founder refit, the pedigree and the family phase read the released labels as hard evidence, and their own models absorb label errors. At the budget, parent edges were lost on four of the twelve designs tested on known truth (up to 7 of 98). Label pairs between 0.9 and 0.999 were 1.5 to 19 % wrong, and the posterior is overconfident at the top as well; the fix is later stages reading the label posteriors |
| Intermediate panels: discovery and local selection (0.85, 2 supporters), context refit (0.99, 2) | | unchanged: not user-facing; assembly reads them as hard calls, so the level trades information against error. On known truth both the budget (more chimeric junctions: founder allele errors +185 % on one design) and the more probable allele (wrong uncertain calls reach the final panel: +263 % on another) did worse than these levels; their probabilities are also overconfident. The fix is assembly reading allele probabilities |
| Site quality: flag at P(clean) < 0.5; artefact separation 3; 2 expected non-major carriers | | unchanged, not releases ([ec](evidence.md)): the first is the Bayes classification of a site into one of two classes (on known truth, flagging every site not clean at 0.999 removed almost every site); the second requires the artefact class to be identified; the third removes sites without segregating information |

**Family phase.** A replay of the release with its scores kept (seven designs) tested both posteriors.
- **Genotype posterior:** calibrated or conservative wherever the model's assumptions hold.
- **Orientation (phase) posterior:** conservative by two orders of magnitude on short reads. The release site model
  redrew a departing pair from the cohort genotype law with a random orientation, which put a floor of about ε·pq on
  the wrong orientation of every heterozygote. Each departure now touches one homologue ([phase](phase.md)).
  At the budget the phased share then holds or rises on most designs, while the conservative pair law withheld a
  third of correctly phased heterozygotes.

Two exceptions remain, both outside the phase model:
- **Simulated "hard" sites.** The variant caller misses the ALT allele at most carriers, and the founder refit
  follows the corrupted reads. The observation model has no miss process (model audit, section A).
- **Realistic long-read and contaminated designs,** where whole stretches are misphased under confident labels. The
  labels come from the panel and the painting.

At the budget, on the design with 1 % foreign reads, released genotypes fall from 98.9 % to 95.6 % and the error
among them from 0.39 % to 0.14 %. Where reads say little (low depth, sparse sites) the genotype posterior is capped by
the departure rate, estimated from reads that disagree with the labels, mostly read artefacts that change no true
allele. So the budget withholds most genotypes there although the released ones are far more accurate than it
requires: on a sparse simulated design at 1x, 7 % are released, at 0.03 % error. Separating observation outliers from
true departures is the fix (model audit, section A).

**Painting.** The painting's release posterior is not calibrated:
- on a short-read design, label pairs between 0.9 and 0.999 were 1.5 to 2 % wrong and those claimed at 0.999 to
  0.9999 were 0.4 % wrong;
- on the long-read design with 1 % foreign reads, 1 to 19 % were wrong at every level.

Its labels are also the evidence of the founder refit, the pedigree and the family phase. Withholding the uncertain
ones lost parent edges, because those stages' own failure models absorb label errors. The level stays until they read
label posteriors (model audit, section B).

**Founder refit.** The refit still decides each allele as the posterior mode under its estimated class prior. It then
releases an allele it decides (two or more scoring carriers, or a fill) only when that allele's posterior reaches the
budget, and otherwise releases it unknown; a call with fewer scoring carriers keeps its upstream call.
Requiring the budget of a change instead kept the painted allele whenever a change was refused, and that allele was
often the wrong one (founder allele errors rose 13 % on a clean short-read control). Before the release rule, the
refit's changes were wrong 7 to 49 % of the time on known truth:
- most of the wrong changes on short reads sit at the simulator's hard sites;
- on the clean short-read control, a quarter of the changes were wrong without any artefact.

Implementation: [science/shared/parameters.py](../../haplotype_reconstruction/science/shared/parameters.py), [science/phase/parameters.py](../../haplotype_reconstruction/science/phase/parameters.py), [science/phase/release_kernels.py](../../haplotype_reconstruction/science/phase/release_kernels.py), [science/refit/run.py](../../haplotype_reconstruction/science/refit/run.py), [science/assembly/alleles/parameters.py](../../haplotype_reconstruction/science/assembly/alleles/parameters.py).

Parameters by name: `RELEASE_ERROR`, `RELEASE_POSTERIOR`, `RELEASE_LOG_ODDS`, `genotype_posterior`, `phase_posterior`, `set_posterior`, `junction_pin_nats`, `multimodal_nats`, `certain_nats`.

Cost and scope: O(1).
