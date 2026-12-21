# Running a cross

## Prepare observations

Use an indexed multi-sample VCF or BCF with biallelic SNPs and `FORMAT/AD` counts
for REF and ALT. Select the samples belonging to the analysis before starting.
The pipeline does not use cohort labels, generation, sex or known-parent metadata
as an eligibility filter: every sequenced sample is a target, and every other
sample is a parent candidate.

Contig names must match the variant header and genetic map exactly. Configure the
contigs explicitly and keep their order fixed. Within records, the sample axis is
canonical by sample name; published sample columns and per-sample tables return to
input order. Loader-dropped variants and site-quality exclusions are separate
quantities. The input VCF FILTER is not the package's site filter; exported r1–r5
FILTER values describe the package's decisions.

Check the pedigree assessment for each sample. An empty relationships row can mean
that the configuration is unresolved. Only a released zero asserts that neither
parent was sampled. The amount and quality of informative material affect the
evidence for each claim. A map length alone cannot determine which claims will pass.

## Configure the run

Save this as `cross.toml`, replacing the observation/map paths and contigs with
your data. This example uses a supplied map and leaves the fallback rate at its
schema default.

<!-- check_docs: config -->
```toml
version = 4
preset = "generic"

[run]
output = "run"

[input]
kind = "vcf"
vcf = "data/cross.bcf"
contigs = ["chr1", "chr2", "chr3", "chr4", "chr5"]

[genetic_map]
file = "data/cross.map"
```

`generic` supplies no contig list. `tromau` supplies the preset's configured
22-contig list; it supplies neither a data path nor sample metadata. A preset is a
base configuration, not a parentage assertion. Only these two named presets are
provided.

Relative paths resolve against the **working directory**, not the directory
containing the TOML file. Keep that directory fixed across invocations, or use
absolute paths appropriate to your own machine. Precedence, from lowest to highest,
is schema defaults, preset, TOML, ordinary CLI options, then repeatable `--set`
overrides. Unknown keys and invalid values are errors. See the generated
[settings reference](../reference/settings.md).

Pedigree decisions use the composite log likelihoods directly.
The composite evidence is not claimed to give calibrated posterior probabilities.

```sh
haplotypes run cross.toml --cores 8
haplotypes status run
haplotypes status run --json
```


Readers and resumers accept compatible checkpoints, `run-record-v5` invocation
records and exports written by releases from the `4.15` layout floor through
the installed release on major line `4` (scientific product reuse still checks
each stage's code and derivation identity; see
[Resume and source identity](#resume-and-source-identity)). Run directories and
exports outside that compatible range must be re-run in a new output root. A
refusal names the recorded writer release; artifacts without that provenance
are reported without a recorded writer release.

`run` initialises a new run automatically and resumes compatible publications on
later invocations. An explicit `init` is needed before separate workflow step
commands; see [workflow mode](workflow.md).

## Supply a genetic map

A map gives cumulative centimorgans, not a local per-base rate. A headerless
four-column file uses `chromosome marker_id cumulative_cM position_bp`; a headed
three-column file uses `chromosome position_bp map_cM`:

```text
chromosome position_bp map_cM
chr1 1 0.0
chr1 1000001 5.0
chr1 2000001 15.0
```

Positions must increase strictly within each contig, and cumulative cM must be
finite and nondecreasing. Coordinates use the same reference as the VCF; no offset
is applied. A plateau is a zero-distance interval, not missing map information.
A supplied map interpolates between knots; `[genetic_map] rate_cm_per_mb` supplies
unmapped contigs and the tails outside the knots.

Check the cM column before using a four-column PLINK file. Many such files carry 0 in every
row as a placeholder for an unknown genetic position. The file is then read as a real map in
which the whole contig between its first and last knot has zero genetic length: no
recombination is allowed there, and only the tails outside the knots take the fallback rate
(0.05 Morgans for the next 1 Mb at the default 5 cM/Mb). The loader warns when all knots
on a contig have the same cM and keeps the supplied map. For a contig without a known map,
leave it out of the map file so that the fallback rate applies to all of it.

Genetic coordinates determine the copying and transmission transitions. Both `veto` (the default)
and `ignore` keep the configured map. With `adopt`, [relatedness](../methods/relatedness.md#rl20) can
update the fallback rate before discovery. This can change the paintings and therefore the evidence for
parentage.

The [pedigree decision](../methods/pedigree.md#pd18) uses the same estimated-error budget at every map
length. A short panel may support a precise answer for one sample and leave its sibling unresolved.
See `pedigree/budget_assessment.csv` for the statement selected on each row.

Generating maps in a simulation are separate from the inference map.
The simulator can also use a different read model from inference. For example, the call-set
artefact model uses a hom-ALT miss factor of 0.02 relative to heterozygotes. The fitted
allele-loss model uses a homozygote factor of zero.

## Resources and stopping

`--cores` is the total process/thread ceiling, bounded by the available CPU
allocation. `--contig-lanes` controls concurrent contig work; `--serial` runs it
one contig at a time. `--memory-limit` sets an execution capacity, for example
`--memory-limit 16G`; it is not a scientific search budget. The scheduler observes
memory pressure and reduces admission/concurrency. Resource pressure must not
silently change model decisions. Insufficient resources can stop a task with an
explicit error; valid completed publications remain reusable.

```sh
haplotypes run cross.toml --cores 8 --contig-lanes 1 --memory-limit 16G
haplotypes run cross.toml --cores 8 --stop-after relatedness
haplotypes run cross.toml --cores 8 --serial --max-contigs 1
```

`--max-contigs` limits the number of unpainted contigs selected for
painting in that invocation. It implies serial execution and a stop after painting.
Even a limit of one can require assembly of every analysed contig for calibration. The available clean stop points are relatedness, discovery and
painting. They are cuts of the same graph, not alternative models. Contig-subset
commands cannot satisfy a genome-wide prerequisite by omitting its other contigs.
The painting's outlier rate and evidence strengths are estimated once per run from
every analysed contig's final assembly. A run restricted with `--contigs` or
`--max-contigs` that reaches painting first assembles every analysed contig and
calibrates, then paints and publishes site allele-loss profiles for the selected contigs.
The run-wide site allele-loss fit requires the profiles of all analysed contigs; the
refit-priors step then creates every contig's refit histogram and pools the priors.
For parallel jobs on shared storage, use the [workflow commands](workflow.md).

## Resume and source identity

Resume checks each publication's derivation: consumed inputs, scientific parameters,
upstream identities, code dependencies and numerical policy. A release label
alone does not enter these identities. It does not trust a
completion marker alone. A changed consumed input payload is refused; touching a
file without changing consumed content does not change that identity. The source
binding includes alleles, relevant read counts, fallback GT classes where AD is
unusable, contig length and loader drop counts. Genotypes at usable AD rows and the
input FILTER column are outside that payload. Avoid editing an input while a run
is active.

Changing a scientific setting, map, contig order or numerical environment can
invalidate the binding; use a fresh run/checkpoint root for a different analysis.
Commands require a checkpoint root with the current layout. Resume is at published-product
boundaries. Family phase can resume from its last published boundary.

Pedigree validates published upstream identities before scheduling preparation or the budgeted decision.
To publish refit, repaint and pedigree preparation on separate nodes, see
[Several nodes, one checkpoint root](workflow.md#several-nodes-one-checkpoint-root).

### Which code a record depends on

A stage's records depend on that stage's own code and on the code it uses from earlier stages, never on a later
stage. Editing pedigree code leaves the evidence, relatedness, discovery, selection, assembly and painting records
of an existing run usable; editing discovery code invalidates discovery and everything computed from it. The test
suite keeps the stages' code lists apart.

### Reusing records after a source edit

Even an edit that cannot change a result (a comment, a refactor, a speed-up with identical output) changes the
code a stage's records depend on, and the next command does not find them. To keep them, name the edited stages
once, or all of them:

```sh
haplotypes run cross.toml --reuse-records all --cores 8
haplotypes run cross.toml --reuse-records discovery selection assembly --cores 8
```

A later stage's code includes the earlier-stage modules it uses, so an edit to a discovery module changes the code
of every stage after discovery too. Name every stage whose code the edit reaches, or use `all`: a stage that is not
named and whose existing records were made by other code cannot be computed again in the same run folder (the store
never replaces a record), and the command stops with the record mismatch. Naming only some stages is for an edit that
reaches only those, for example a pedigree-only edit with `--reuse-records pedigree`.

The run folder remembers, for every stage, the package sources under which its records were last read or written
by a successful command (`CHECKPOINTS/code/`). For a named stage the records are then looked up under those
remembered sources and not the installed code; records of later stages derive from them in the usual way. The stage names
are the packages under `stages`: `evidence`, `relatedness`, `discovery`, `selection`, `assembly`, `painting`
(including the run calibration), `refit`, `pedigree`, `phase`, `recombination`, and so on; an unknown name is
refused with the list. `all` means every stage the run folder remembers sources for.

- It is off unless you ask for it, and it is a state of the run folder: once set, every later command on that
  folder (`run`, the step commands, `report`, `evaluate`, `export`, `status`) applies it, until
  `--reuse-records none`. The reading commands (`report`, `evaluate`, `export`, `status`) write nothing into the
  checkpoint folder, so archived and read-only run folders stay readable. An explicit
  reuse selection on a reading command applies to that invocation. Computing
  commands save changes to the run folder's reuse state.
- Every command run under it prints a line naming the reused stages (`status` shows them in its report), the ledger
  `CHECKPOINTS/code/ledger.json` records each change of the state and each computing command run under it, with its
  time, and `haplotypes status --json` shows it under `records_reused`.
- A stage can be named only after a command of this version has read or written its records without the override.
- Nothing checks that the edit left the results unchanged. A run made with the override is reproducible only as
  far as that judgement holds; for a result that must be reproducible from the released code, run it afresh.

The `init` stage includes the simulated data of a simulation run.

### Copying a run up to an earlier stage

A run folder never replaces a record, so it cannot be taken back to an earlier stage. `copy` makes a new run folder
that holds a run's results up to the stage you name, and only reads the original:

```sh
haplotypes copy run redo --through discovery
haplotypes run redo/config.toml
```

The stages are `init`, `evidence`, `relatedness`, `discovery`, `selection`, `assembly`, `painting`, `refit`,
`pedigree`, `phase` and `recombination`; without `--through` the copy holds every recorded stage. The copy has the
original's settings with its own output path and is independent of it. A stop point the original was given
(`--stop-after`) is not copied: the copy runs to the end unless you name one again. The command prints how to continue.

Name contigs to copy only their results:

```sh
haplotypes copy run chr20_redo --through discovery --contigs chr20
haplotypes reconstruct chr20_redo/config.toml --contig chr20
```

The other contigs then bring only the records that these results were computed from. A run pools some estimates over
its contigs: the observation pilot (read by discovery), the painting calibration, the founder refit's priors and the
pedigree. A copy of one contig up to `discovery` therefore also holds the evidence and pilot fits of every contig,
and one up to `painting` their assemblies. It is still the same run: `haplotypes run` on it computes whatever is
missing for every contig.

A run that was last made with `run.exclude_contigs` keeps that contig selection in its copy, so `haplotypes run` on
the copy continues the same selection. The exception is a copy of only contigs that the selection leaves out: it
has nothing of the selection and analyses every contig.

To continue with changed code, add `--reuse-records all` to the first command on the copy. It accepts the copied
records as they are and computes later stages with the installed code; the copy prints this when the records were made
by other code. Two stop points need care, because one package's code is used on both sides of them: selection also
runs assembly code, and painting's package also holds the contamination decision and the repaint. After a change to
assembly code copy through `discovery`, and after a change to painting or refit code copy through `assembly`.

- The source may be unfinished or still running. The copy holds what was recorded, and the command names each contig
  whose chosen stage was unfinished.
- Tables, exports, logs and invocation records are not copied; the next command on the copy writes its own.
  `copied_from.json` and `haplotypes status` say where a copy came from.
- The new folder appears only when the copy is complete.
- If the original's mapping settings were changed with `haplotypes recombination`, continue a copy that ends before
  `recombination` with the original settings, or use `haplotypes recombination` once its phase is complete.

`status` reports durable products and recorded progress without decoding large
scientific payloads or reading the task log. It checks completion certificates
against committed container headers: every referenced record must still be the
version present when completion was checked and published. A later replacement
makes the certificate stale. Scientific resume independently checks derivations.

Stage publications save disposable `*.ckpt.index.json` header snapshots beside
the checkpoint containers. Status reads those snapshots and scans subsequent
appends; a missing, truncated or stale snapshot falls back to scanning headers.
It writes nothing, so archived and read-only checkpoint roots remain usable.
The status latency target is ten seconds for an N = 320 run with saved indexes.
A long unpublished tail, missing indexes or slow storage can require a full
header scan. Status reads compatible `run-record-v5` invocation records and checkpoint layouts from `4.15` through the installed release on major line `4`.

The run log prints progress every ten minutes and at each chromosome/stage
completion. It reports completed/known executor calls, running tasks, claimed CPU
slots and the memory governor's sampled live memory. Known totals grow when a
task expands into components or blocks; claims describe scheduler occupancy, not
measured operating-system CPU utilisation. These observations never control
scientific work. Once per contig per invocation, a warning identifies checkpoint
storage contention when publish lock waits exceed half the summed task wall time
across the most recent completed tasks (up to 32, after at least 8). The task log
retains publish lock-wait and fsync seconds for diagnosis. Refinement cap summaries appear once per chromosome and stage
(count or polish), with totals and affected component-level unit counts. The full
fit labels, individual counts and limits stay in component checkpoint records.

A clean stop is distinct from completion. SIGTERM and SIGINT stop workers,
release run-owned resources and record the attempt as `interrupted`, distinct
from `failed`. Resume the same command to reuse committed products. Allow the
process time to clean up before forcing a kill; SIGKILL cannot unwind cleanup. CLI exit codes are 0 for
success/clean stop, 2 for settings or checkpoint mismatch, 3 for input errors,
4 for resource errors, 130 for interruption, and 1 for an unexpected failure
with an error report.

## Leaving contigs out of the final analysis

Set the configured contigs to leave out in the run section:

```toml
[run]
exclude_contigs = ["chr7", "chr12"]
```

You can change this on an existing run without initialising again:

```sh
haplotypes run cross.toml --set 'run.exclude_contigs=["chr7"]' --cores 8
```

Evidence and the relatedness fit still use every `[input] contigs` entry.
The observation pilot that supplies the outlier rate uses the included contigs,
as do the painting calibration rounds and their final pool.
A `run` never schedules discovery, selection rounds, assembly or its contexts,
painting or refit for an excluded contig, including with `stop_after` or
`max_contigs`. Existing reconstruction records stay available. An explicit
`reconstruct --contig` command can publish a final assembly for an excluded
contig under the current observation pilot. Painting calibration covers the
included contigs. Returning to a previous selection reuses its reconstruction
records.

Pedigree, family phase, recombination, export, evaluation and per-contig
reports use the included contigs. Relatedness families can still use evidence
from excluded contigs. To remove a contig from relatedness as well, remove it
from `[input] contigs` and start a new run. Unknown contig names and an empty
remaining set are errors. When no informative component remains, the pedigree
withholds every answer.

Each nonempty exclusion set has its own observation pilot and dependent records,
including relatedness, reconstruction, painting calibration and contamination.
The initialized inputs, evidence and evidence-only released sites are shared.
Its reports and exports are in `RUN/analyses/<included-set digest>/`; the directory's
`analysis_contigs.json`, export `manifest.json` and evaluation `summary.json`
list the configured, included and excluded contigs. Earlier sets remain readable and changing back reuses their
products. `status` lists the current set and that set's workflow markers.
`RUN/analysis_selection.json` owns the active selection. Ordinary shards keep
`RUN/config.toml` unchanged; it describes the initialized settings. Those settings include the
limits of the command that initialised the run: `[run] stop_after`, `[execution] max_contigs`
and the resource settings (cores, contig lanes, memory limit, scratch). None of them changes a
result, and the file is kept exactly as written so that the run stays reproducible. A later
`haplotypes run RUN/config.toml` therefore applies the same limits again: a run initialised
with `--stop-after relatedness` stops after relatedness each time, and one initialised with a
contig limit paints at most that many additional contigs per invocation. To carry the run to the end, run the original
configuration without the limit (`haplotypes run cross.toml --cores 8`), or override the saved
value on the command line (`--set 'run.stop_after=""'`, `--set 'execution.max_contigs=0'`).
Workflow
commands using that recorded file, and the recorded-run commands, read the active
selection from JSON unless explicitly overridden. External configurations and
Python Settings objects specify their own selection. Use the same `--set` on
each shard when scattering a new selection. Do not change the active selection while
submitting shards for another set. A `phase --contig` or `pedigree --contig` shard refuses an excluded
contig. `reconstruct --contig` uses the configured contig list. `pedigree` and `report`
use the same selection as `run`.

The Python reader can select a stored analysis set explicitly:

```python
from haplotype_reconstruction.results.reader import Results
included = Results("RUN", exclude_contigs=("chr7",))
original = Results("RUN", exclude_contigs=())
```

An empty exclusion uses the ordinary output paths and identity parameters. Code
source hashes still change when upgrading software; source identities are checked
independently of the exclusion setting. Use the same software version while
resuming and changing sets.

## Re-export

`haplotypes export run destination` writes a finished run's released founders and
samples to a new or empty directory. `--products` selects what is written: the default is
`founders samples`; `--products founders samples tracks` adds per-component founder tracks
(`--products tracks` alone writes only the tracks); `--format bcf` selects BCF; `--no-full-length`
selects kept sites only.
It reads the run's released site metadata and never needs to reopen the original
VCF. See the [output dictionary](outputs.md) for missing calls, phase sets and indexes.
