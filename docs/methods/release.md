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
| Pedigree sibling guard: a witness's full-sib prior (the cap of its vote) | 0.67 / 0.96 / 0.99 in support bands cut at 0.5 / 0.75, fitted on known truth (4.17) | removed: estimated per guard pass from that pass's family checks, an isotonic empirical-Bayes share in support with the rule of succession per block ([PD23](pedigree.md#pd23)), not a release level; with no nonzero signed check in the run, the rule of succession on the witness's relatedness member support, (s U + 1) / (U + 2) over the U support units (price at most ln(U + 1)). The full-sib shares by those bands were 0.987 / 0.993 / 1.000 on the 4.32 benchmark. On the 25 simulated 4.32 runs with a guard and on TroMau no guard decision changed, and all 6,558 hypothetical sib-as-parent edges stay withheld. The transmission vote's coverage changed on adq: its lower prices set aside true sibs, 5 true edges lost the test (34 to 29 tested edges) and 4 were refitted and kept |
| Pedigree transmission vote: a witness's non-child role prior | 0.01 | removed: derived from segment length and the declared painting-failure law, eps(L) / 5 per segment, in log space ([PD29](pedigree.md#pd29)): 0.0363 for 1 Morgan, 0.022-0.041 over the benchmark's segments of 0.59-1.13 Morgans. Refitted on 22 simulated 4.32 runs (1,614 tested edges with the 4.32 witness lists): no decision changed against 0.01 or against 0.0363 for every segment, and both double grandparents stay withheld |
| Pedigree and relatedness cut-offs on decision statistics | ln 49 for orientation, 0.01 for exclusion, 10 nats for the map-scale guard and the relatedness family filter, ln 1000 for the sibling guard and the transmission vote | The budget's numbers on each statistic: `RELEASE_ERROR` as the [exclusion test's](pedigree.md#pd22) family-wise level; `RELEASE_LOG_ODDS` for the [orientation](pedigree.md#pd06) (smoothed full-fit order counts: reachable only with at least 499 kept sweeps, which the settings check), the [map-scale guard](pedigree.md#map-scale) and the relatedness family filter (profiled and composite deviance contrasts), and the [sibling guard](pedigree.md#pd23) and transmission vote (profiled scores). These are cut-offs on decision statistics, not calibrated posteriors; replays changing them one at a time gave byte-identical pedigree outputs on the tested designs |
| Pedigree release resampling | 0.95 / 0.95 / 1.0 for low material, 0.7 / 0.7 / 0.8 for standard material | The [regime-specific cutoffs](pedigree.md#material-units) apply to configuration bootstrap, parent bootstrap and leave-one-unit-out stability fractions. |
| Founder refit: an allele it decides (a called cell with a class prior, or a fill) | released as decided | released when its posterior log odds (the class prior, or flat for a fill, plus the carriers' reads) reach `RELEASE_LOG_ODDS`, decided on the final column, else unknown (counted with the ambiguous alleles). A call with one scoring carrier is published unknown: the refit cannot identify it, and its upstream call was released at local selection's search level (0.85, 2 supporters), not at the budget; the inference panel keeps it (the repaint and the family phase read it). A call with no scoring carrier keeps its upstream call, and the export withholds it unless a painted carrier observes it |
| Founder site posterior: multimodal abstention | second optimum within 20 nats | within `RELEASE_LOG_ODDS` |
| Assembly completion fills (cavity fill 0.99 with 2 supporters, occupancy gate, boundary links) | released | removed: the fill posterior was not calibrated ([u03](assembly.md#u03)) |
| Read-model choice | 2 standard errors of the held-out gain | the larger held-out log likelihood (not a release: [ec21](evidence.md#ec21)) |
| Founder site posterior: certainty of a founder fixed at the mode | 20 nats | unchanged: a numerical tolerance, not a release (a fixed founder's marginal error is at most about 2e-9 per flip) |
| Founder refit: two favouring carriers for a change | 2 | unchanged, not a release: an identification rule (with one carrier a wrong allele and a sample that does not carry the row are the same observation) |
| Painting: a sample's unordered label pair in a bin | 0.9 | published calls at `RELEASE_POSTERIOR` (4.36): the painting tables, the pair sharing and the founder release's carrier rule read them ([pr13](painting.md#pr13)). The evidence release stays at 0.9 (`minimum_release_posterior`), not a user-facing call: the pedigree's schedules and map-scale frames and the family phase's tie boundaries read it, and the contamination screen, the founder refit, the pedigree's label errors and the family phase's site errors and local-phase withholding read the label posterior stored beside it ([pr13](painting.md#pr13)). These stages absorb label errors in their own models, and reading the budget there lost true parent edges (adq 33 to 28 of 98, through a clean parent the contamination screen flagged; sr003 122 to 120) and fragmented phase sets (+8 to +45 %). Label pairs between 0.9 and 0.999 were 2.1 to 4.8 % wrong on 30 simulated designs (0.2 to 5.4 % of released bins, 30 to 98 % of the wrong ones); the fix for the later stages is reading the label posteriors |
| Intermediate panels: discovery and local selection (0.85, 2 supporters), context refit (0.99, 2) | | unchanged: search levels, not releases. Discovery's calls seed the bank's starts (they differ from its latent rows at about 1 in 100,000 cells); local selection's calls feed the bank's later proposals, the painting, the context refit and the founder refit's start; the context refit's feed only the bank's proposals. On known truth both the budget (more chimeric junctions: founder allele errors +185 % on one design) and the more probable allele (wrong uncertain calls reach the final panel: +263 % on another) did worse than these levels. Their probabilities are overconfident (4.36, 30 designs: local selection's calls stated at 0.999 to 0.9999 were 1.8 % wrong, and no level on its probability reaches the budget on most designs), so a level on them cannot carry the budget. The supporter rule corrects the overconfidence of single-carrier cells: calls withheld by it alone were 3 to 38 % wrong per design, and adding them to the founder refit's start raised founder allele errors on every design tested. These levels reached a published panel through the founder refit's calls it cannot re-test: those with one scoring carrier are now published unknown (row above); those with none stay with the export's carrier rule, since withholding them too dropped correct calls that pooled painted carriers observe (all 525 and 1,355 such calls were right on two clean simulated designs) |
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

**Painting.** The painting publishes its calls at the budget (4.36) and keeps a second, evidence release at 0.9 for
the later stages. Its posterior is not calibrated. Pooled over 30 simulated 4.35 runs (fine painting, both tracks
anchored), released label pairs were wrong at these rates (a calibrated posterior would give the second figure):
- qF in [0.9, 0.99): 4.75 % (3.87 %); [0.99, 0.999): 2.14 % (0.35 %);
- [0.999, 0.9999): 0.51 % (0.03 %); at least 0.9999: 0.10 % (three quarters of these are panel errors that no release
  level removes).

All published pairs are 0.11 % wrong, against 0.16 % at 0.9. The pairs between 0.9 and 0.999 are 0.2 to 5.4 % of the
released bins of a design but 30 to 98 % of its wrong released pairs (long reads with 1 % foreign reads: 12,314 of
20,977). The published calls are what users read: the painting tables, the pair sharing and the founder export's
carrier rule.

The contamination screen reads the label pair posterior instead (its painted genotype law, 4.36; painting.md,
Contamination).
The founder refit reads the decoded pairs with their posterior masses ([fr08](refit.md#fr08), 4.36). The pedigree
and the family phase read the evidence release, the pedigree with its own label-error terms (the label posterior's
error of each released label, 4.36, and its label-error allowances). Moving these readers and the 4.35 screen to the
budget as well was tested by re-running five designs from the
painting:
- on the long-read design with 1 % foreign reads in every library and no contaminated one, the contamination screen
  (which reads painted genotypes from the released classes) flagged three more libraries; the flagged parent's
  offspring lost 7 true parent edges (2 were gained: 33 to 28) and family-phase genotype errors rose 11 %;
- one short-read child lost both parents (122 to 120), with no change of the screen: the founder refit reading the
  budget alone loses them;
- phase sets rose on every design, from 8 % to 45 % (not with the refit alone at the budget).

A replay of the refit alone at the budget changed its decisions little (wrong changes 1,991 to 1,762, correct fills
9,850 to 9,255 over 30 designs), but the refit's founders at the budget cost that child its parents and raised
family-phase genotype errors 1.6 % on the long-read design. The evidence level stays until those stages read label
posteriors (model audit, section B).

**Founder refit.** The refit still decides each allele as the posterior mode under its estimated class prior. It then
releases an allele it decides (two or more scoring carriers, or a fill) only when that allele's posterior reaches the
budget, and otherwise releases it unknown. A call with one scoring carrier is published unknown and kept in the
inference panel; a call with none keeps its upstream call, which the export withholds unless a painted carrier
observes it. A one-carrier call is local selection's, released at 0.85 with two supporters. On known truth (4.36)
these calls were 0.36 to 5.6 % wrong locally on the ten benchmark designs and 0 to 0.18 % on the suite's four
simulated designs. Publishing them unknown cut the exported founder allele errors by 3.6 % (389,235 to 375,109 over
73 contigs of 12 designs, no design worse; errors after segment switches 41,649 to 37,194, up by 25 and 16 on two
designs) and withheld 0.002 to 2.2 % of the exported calls. Withholding the calls without a scoring carrier as well cut
more errors on the benchmark designs but dropped calls the export keeps through pooled painted carriers (1 to 4 % of
the calls on three suite designs, all of them right on two). Dropping such calls from the inference panel too (tested
with every call the refit cannot re-test) cost the family phase released genotypes that were mostly right (0.08 to
1.1 % wrong), so the repaint and the family phase still read them.
Requiring the budget of a change instead kept the painted allele whenever a change was refused, and that allele was
often the wrong one (founder allele errors rose 13 % on a clean short-read control). Before the release rule, the
refit's changes were wrong 7 to 49 % of the time on known truth:
- most of the wrong changes on short reads sit at the simulator's hard sites;
- on the clean short-read control, a quarter of the changes were wrong without any artefact.

Implementation: [science/shared/parameters.py](../../haplotype_reconstruction/science/shared/parameters.py), [science/phase/parameters.py](../../haplotype_reconstruction/science/phase/parameters.py), [science/phase/release_kernels.py](../../haplotype_reconstruction/science/phase/release_kernels.py), [science/refit/run.py](../../haplotype_reconstruction/science/refit/run.py), [science/assembly/alleles/parameters.py](../../haplotype_reconstruction/science/assembly/alleles/parameters.py).

Parameters by name: `RELEASE_ERROR`, `RELEASE_POSTERIOR`, `RELEASE_LOG_ODDS`, `genotype_posterior`, `phase_posterior`, `set_posterior`, `junction_pin_nats`, `multimodal_nats`, `certain_nats`.

Cost and scope: O(1).
