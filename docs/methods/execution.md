# Execution, storage and interfaces

The dependency graph expresses model prerequisites; one runtime owns process, CPU, memory and compilation effects. Scientific functions receive explicit typed parameters, arrays, streams and capabilities. Products resume only under compatible derivations. Runtime scheduling and validated storage routes must preserve scientific decisions. T is tasks, C contigs, R records and D decoded bytes in the cost notes.

The sections below identify semantic units, not separately configurable pipeline steps. [Outputs](../user/outputs.md), [record contracts](../reference/records.md) and [costs](../developer/costs.md) describe their public boundaries.

<a id="eng-01"></a>
## eng-01 Stage registry and pipeline order

Describe stages, record dependencies and legal command cuts as graph data. Registry order is a naming convention, not execution order. Reject unknown stage names before scheduling. Stage modules supply tasks and typed adapters; the generic graph engine contains no hard-coded scientific imports.

Implementation: [stages/graph.py](../../haplotype_reconstruction/stages/graph.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(C) graph nodes per fixed stage set, plus explicit dynamic tasks.

<a id="eng-02"></a>
## eng-02 Fail-fast pre-run checks and run preparation

Resolve cores within process affinity. In automatic mode use the tighter of this count and the visible Linux
cgroup CPU bandwidth limit. Read the quota and period at each visible ancestor of the process (v2 `cpu.max` or
v1 `cpu.cfs_quota_us` and `cpu.cfs_period_us`). Round a fractional quota up so that a run with 1.5 CPUs can use
two workers for part of each period. An absent or unlimited quota leaves the affinity count unchanged.
An explicit core count may exceed the bandwidth quota within the affinity mask, in which case the kernel can
throttle the run.

Validate source/sample/contig requirements, resolve parameters and maps, and check checkpoint layout before work. Parentage is assessed only after the paintings are available. Bind one resolved run configuration and realised simulation seed. Invalid user input fails at this boundary with an explicit reason.

Implementation: [interface/run.py](../../haplotype_reconstruction/interface/run.py), [stages/graph.py](../../haplotype_reconstruction/stages/graph.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(contigs). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="eng-03"></a>
## eng-03 Driver stage sequence and global barriers (dependency graph)

Execute only declared dependencies: relatedness waits for all evidence, reconstruction needs its own contig evidence, pedigree needs relatedness and all painting, and phase needs pedigree, painting and refit. Refit may start immediately after painting. Expansion/gather and critical-path scheduling do not create scientific barriers. Downstream phase and recombination never feed back into upstream models.

Implementation: [stages/graph.py](../../haplotype_reconstruction/stages/graph.py), [interface/run.py](../../haplotype_reconstruction/interface/run.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(T) dependency scheduling plus stage work; keyed gather retains order independently of completion.

<a id="eng-04"></a>
## eng-04 Run modes: stop points, shards, serial mode, max_contigs

Implement run, workflow steps, stop points, serial mode and contig limits as cuts of the same graph. Serial visits contigs in bound order; a contig limit counts pending contigs and stops cleanly. Workflow scatter commands consume checked prerequisites after init. Explicit workflow steps define the scatter and gather boundaries. Every mode retains identical derivation checks.

Implementation: [stages/graph.py](../../haplotype_reconstruction/stages/graph.py), [interface/run.py](../../haplotype_reconstruction/interface/run.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: Graph-cut selection scales with graph size; serial mode changes concurrency only.

<a id="eng-05"></a>
## eng-05 Per-contig reconstruction unit (contig_work)

Carry one contig-affine founder evidence view through selection rounds, context assemblies and final assembly, reusing checked intermediate publications. Final assembly may consume its private workspace, which must not be reused afterwards. Release it before painting, whose own capability reads all-sample evidence. Reports consume published results rather than retaining assembly internals.

Implementation: [stages/graph.py](../../haplotype_reconstruction/stages/graph.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: Resident state scales with decoded discovery/evidence and assembly workspaces; the per-contig view avoids repeated full copies.

<a id="eng-06"></a>
## eng-06 Stage and code identities

Compute derivation identities from explicit parameters, upstream bindings, input construction, adapter/codec code closure, numerical policy and tie settings. Bind consumed source content rather than timestamps. Distinguish the parent-edge conditioning digest from its product derivation. Resource allocation values, output paths and output selections do not enter scientific identities. The static code closure follows imports into engine and store modules, so edits to their source, including scheduling-only edits such as the contig-lane width, change derivation identities by design: earlier checkpoints are recomputed rather than reused.

Implementation: [core/digest.py](../../haplotype_reconstruction/core/digest.py), [store/identity.py](../../haplotype_reconstruction/store/identity.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: Source-closure hashing per distinct code identity plus canonical small-record serialisation.

<a id="eng-07"></a>
## eng-07 Identity binding, resume and invalidation graph

Read or publish scientific products only through identity-checked protocol requests. Bind the expected derivation before reusing data and refuse mismatches rather than overwriting scientific history. Propagate upstream derivations through the graph and bind independent source payloads at their first reader. A copied checkpoint root retains its bindings; changing a path alone does not create an independent result.

Implementation: [store/store.py](../../haplotype_reconstruction/store/store.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: Identity/control-record reads, without decoding unrelated scientific arrays.

<a id="eng-08"></a>
## eng-08 Completion predicates, completion markers and resume granularity

Decide completion from compatible required products, never from a marker alone. Write workflow markers last after the corresponding cut has checked its products. Resume at each stage’s actual publication granularity; unfinished phase work is recomputed at contig scope. External workflow tools may use markers for scheduling, but stale markers cannot authorise scientific reuse.

Inside the units that can run for hours, a stopped run resumes from the unit's partial progress (`store.progress.UnitProgress`), kept beside its container under the unit's own key and derivation identity (the unit's code, parameters and inputs, and the progress module's code) in `.<container>.progress/`. Discovery blocks snapshot their search state at each expansion boundary (the archive, score cache, soft-birth memo, expansion sets, limits, omissions and counters; not the evidence-only workspaces and their exact fit memos, which a resumed block rebuilds), selection blocks their complete state at each search round, and join batches theirs at each sweep boundary of their panel search (the replay loop, merge index and completed branch searches included), at most every `execution.progress_minutes` (default 5) of the unit's run, atomically replacing the previous snapshot; a unit shorter than that writes nothing. Refinement components whose work reaches `FIT_RECORD_WORK` append every completed sweep and fit to a per-unit container. Only the unit's claim holder writes its progress; the unit removes it right after publishing its record. A resumed unit continues from the saved boundary and publishes the record the uninterrupted unit would have published (only execution counters of what ran can differ: selection cache hits, the discovery diagnostics' fit-schedule counts); progress of other code or inputs is never read, and an unreadable snapshot is discarded with a warning (the unit restarts). The later stages (no unit over a few minutes in any measured run) restart a stopped unit.

Implementation: [store/store.py](../../haplotype_reconstruction/store/store.py), [store/progress.py](../../haplotype_reconstruction/store/progress.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: Required-key/index checks per task or command cut.

<a id="eng-09"></a>
## eng-09 Configuration loading and validation

Load schema defaults, selected preset, TOML, ordinary CLI values and explicit overrides in declared precedence. Resolve paths against the invocation directory, reject unknown keys and validate types plus cross-key constraints. Require the current TOML settings format (`version = 4`) and refuse unsupported versions with a clear format message. The current schema, not an old prose example, defines accepted settings.

Implementation: [interface/settings/load.py](../../haplotype_reconstruction/interface/settings/load.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: Linear in configuration size; no scientific work.

<a id="eng-10"></a>
## eng-10 User settings: classification and mapping to stage configs

Map user settings to the declared parameter fields and resolve auto values from source kind and validated resources. Keep scientific controls separate from scheduling, storage, diagnostics and output selection. Persist the resolved scientific configuration; allow invocation-specific pairwise/export selections outside its identity. The generated settings reference lists the source mapping and defaults.

Implementation: [stages/configure.py](../../haplotype_reconstruction/stages/configure.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: Linear in schema fields and resolved contig descriptors.

<a id="eng-11"></a>
## eng-11 Stage-config constants: classification

Declare every model, search, release and cost parameter by name with provenance in the owning parameters module. Stage configuration supplies those records explicitly. Scientific retry/work budgets remain scientific even when expressed in bytes; validated storage limits affect representation only. Generated references expose defaults without duplicating them in method prose.

Implementation: [stages/configure.py](../../haplotype_reconstruction/stages/configure.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: Linear in parameter declarations; actual K-dependent costs belong to their owning methods.

<a id="eng-12"></a>
## eng-12 Environment switches (hidden state)

**Accretion:** retained with its declared behaviour; see the [accretion register](../developer/accretions.md).

Keep environment access at the application/runtime boundary and document every variable actually read. Pass tie reversal and census options as explicit settings, never hidden science state. Establish the fixed numerical policy before importing or starting numerical runtimes. Unsupported historical environment names confer no behaviour.

Implementation: [core/ties.py](../../haplotype_reconstruction/core/ties.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: Constant runtime setup plus explicit diagnostic configuration.

<a id="eng-13"></a>
## eng-13 CLI commands and option mapping

Expose commands through one parser and schema, with run and workflow steps selecting the shared graph. Standalone export consumes released records; recombination consumes bound phase and edge products and refuses conflicting mapped settings. Status inspects checked publication state. Generate the command reference directly from parser declarations so help and documentation share one source.

Implementation: [interface/cli.py](../../haplotype_reconstruction/interface/cli.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: Parser and command dispatch overhead; selected graph work is separate.

<a id="eng-14"></a>
## eng-14 Checkpoint container: append-only records, crash safety, concurrency

Writers append a header, payload and validating trailer under the container lock. Each publisher waits for a sync
covering its record before the lock is released. A duplicate needs a sync when its readable prefix has no local
durability acknowledgement. This includes recovery after a writer died between writing the trailer and syncing.
A group leader syncs before notifying peers.

The first cold reader in a worker group verifies all payload CRCs. Workers share a temporary verified prefix length
for the same immutable container, identified by device, inode and file identity. Peers recheck the headers, tables of
contents and trailers, then verify any new payload bytes. The prefix expires with the worker group. Truncation or
a same-size rewrite invalidates it. Status snapshots never establish verification. Each reader keeps its own record
index. A writer can recover an interrupted tail and rejects other corruption. A scientific publication rejects an
existing conflicting derivation. Explicitly designated output snapshots may be superseded.

Implementation: [store/protocol.py](../../haplotype_reconstruction/store/protocol.py), [store/container.py](../../haplotype_reconstruction/store/container.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(new records). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="eng-15"></a>
## eng-15 Payload codec

Encode typed payload metadata and array buffers losslessly, preserving axes, dtype, shape and required layout. Validate sizes, checksums and structural metadata on decode. Selective reads decompress only requested groups and verify the enclosing identity before exposing data. Compression level and codec threads affect storage/time, not values.

Implementation: [store/codec.py](../../haplotype_reconstruction/store/codec.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(bytes). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="eng-16"></a>
## eng-16 Checked array windows (store/slices.py)

Expose checked sample/site windows whose bytes equal the corresponding decoded array slices. Each needed physical chunk is fully decompressed with the ordinary codec reader and cached by decoded byte size; NumPy performs all range slicing. Each reader's shared LRU has a default budget that depends on how many distinct array groups the reader opens. With one group it is 1 GiB. With several it is the sum, over at most eight groups, of each group's largest decoded chunk, each counted at no more than 1 GiB, and never less than 1 GiB: up to 8 GiB for a reader of eight or more groups with large chunks. Under that default a group keeps at most the larger of 1 GiB and its own largest chunk, so one sweeping group cannot take another's share. A caller can set a fixed budget, which replaces the default. One chunk larger than the budget is held alone, and a miss holds one transient compressed input. This avoids relying on Blosc2 partial-range arithmetic. Validate requested axes, range and stride, and define whether a returned view remains valid across the next read. Consumers must copy or finish using leased views before reuse. A window route is accepted only after forced comparison with its resident route.

Implementation: [store/container.py](../../haplotype_reconstruction/store/container.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(rows × span) copying plus full decoding of physical chunks on cache misses. Dense painting reads its output flags once and traverses sample tiles sharing a GL chunk, within the existing sample/team and whole-bin workspace bounds. Repeated misses can repeat full decompression; logical requested bytes alone do not bound this cost.

<a id="eng-17"></a>
## eng-17 Temporary mapped arrays (store/mapped.py)

Provide temporary mapped arrays through an explicit storage capability. Flush dirty data before eviction or publication and distinguish scratch lifetime from immutable product lifetime. Mapping and eviction may change residency but never the values read by science. The runtime/store owns files; scientific code receives array access, not paths.
Tasks place these arrays on the run's scratch base, which is `[execution] scratch` or a hidden directory beside the checkpoints. Reserve an array's whole size before its first write. When the filesystem cannot hold it, the task fails with the directory and size named, except the relatedness rate tables, which are recomputed in bounded pieces instead.

Implementation: [store/mapped.py](../../haplotype_reconstruction/store/mapped.py).

Parameters by name: `WINDOW_BYTES`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(size). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="eng-18"></a>
## eng-18 Store layout, layout marker, run manifest, work states

Bind and validate the checkpoint layout before any publication. Init owns the run manifest; scatter tasks can append only their contig container, while gather/init own run-level writes. Require compatible schemas and reject foreign or earlier layouts. Keep markers separate from product authority and temporary kernel/work storage outside the immutable layout.

Implementation: [store/store.py](../../haplotype_reconstruction/store/store.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: Directory/layout inspection and incremental record-index reads.

<a id="eng-19"></a>
## eng-19 Process bootstrap and numerical-library set-up

Validate affinity and establish numerical-library policy before starting the forkserver. Preload the declared import closure before workers begin, initialise their threading runtime safely and enforce declared signatures. Ordinary worker graphs compile missing kernels alongside unrelated ready scientific tasks. Each scientific root waits for the missing compile tasks in its numerical ownership group before entering or expanding, as specified in ENG-27; shared callees retain their compile locks. There is no whole-graph compilation barrier. Simulation init and in-process graphs warm the required kernels before scientific tasks start. One application boundary owns these process-wide effects; importing science must perform none.

Implementation: [engine/kernels.py](../../haplotype_reconstruction/engine/kernels.py), [engine/runtime.py](../../haplotype_reconstruction/engine/runtime.py), [interface/run.py](../../haplotype_reconstruction/interface/run.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: Process/bootstrap and code-closure overhead; compilation runs beside scientific tasks on ordinary worker graphs or before them on eager routes.

<a id="eng-20"></a>
## eng-20 CPU budget tree and the fair-share rule

Allocate claimed teams within one total core budget. Open the startup gate under its declared worker/admission conditions, split contenders fairly and distribute remainders by the prescribed rules. Rebalance at each task-owned kernel call or independent section, never inside a running native kernel. `engine.cpu.thread_team(cap=useful_width)` refreshes and applies the live authority; its cap describes useful parallel work rather than the task’s initial integer thread count. Claims protect running teams until the next boundary, so completed peers’ CPUs can be lent to work already executing without oversubscription. Contig leases may borrow free cores when peers are satisfied and lend while waiting. A task's declared range reaches the whole allocation (`engine.graph.ALL_CORES`; the scheduler grants min(cores, max_cores)); no stage holds a fixed thread cap. A task's declared minimum is admitted before it starts and stays claimed through every later give-back, as running children's CPUs do; a phase capped below it runs fewer threads but keeps the reservation. A long single task re-reads its share at its own step boundaries (relatedness's family search at every search step and contig term), so a task that starts beside discovery on one CPU grows into the CPUs finished tasks free. Every kernel releases the interpreter lock (`nogil`): stages run kernels from concurrent threads of one process (the pedigree screen's chromosome tasks, assembly's component team, concurrent refits, the evidence pools), and a kernel holding the lock would run alone. Resources cannot select scientific candidates.

Implementation: [engine/cpu.py](../../haplotype_reconstruction/engine/cpu.py), [engine/threadmaps.py](../../haplotype_reconstruction/engine/threadmaps.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(workers). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="eng-21"></a>
## eng-21 Process graph tasks

Dispatch independent process tasks through the shared authority, with queued admission followed by a worker CPU seat before running. Preserve keyed output placement and release all tokens/resources on failure. Eager kernel warm-up runs ordinary overload graph tasks, followed after a cold compile by a second graph with fresh workers that verifies the full signature union. Recycle only under the declared safe conditions. Worker exceptions and unexpected exits stop the run while preserving complete published records.

Implementation: [engine/workers.py](../../haplotype_reconstruction/engine/workers.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: Process startup, task dispatch and shared-input transport; scientific task costs dominate.

<a id="eng-22"></a>
## eng-22 ChromosomeExecutor (persistent per-chromosome workers)

Retain contig state on its affinity worker across consecutive tasks. Use the longest-first queue in production, placing results by key; static weighted placement remains exercised by executor tests. Reloadable identity-keyed caches may be evicted on an idle worker under measured pressure; explicit retained references and expansion continuations remain pinned. A worker with pinned live state cannot recycle; an announced retirement returns its continuation position before replacement. Unexpected exit is a failure, including an unannounced successful process exit.

Implementation: [engine/workers.py](../../haplotype_reconstruction/engine/workers.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(tasks). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="eng-23"></a>
## eng-23 Contig lanes and the straggler floor

Plan concurrent contig lanes from pending work and the configured lane limit. Automatic planning targets one lane per 16 allocated CPUs (`CONTIG_LANE_CORES`), bounded by the worker count and with at least one lane. This target chooses lane count; a lane may borrow spare CPUs beyond it. `STRAGGLER_RATIO = 2.0` identifies chains at least twice the upper median positive weight for a proportional CPU floor. Use declared task costs (or learned per-kind wall cost), the contig cost order and straggler floor with the upper median of positive weights; update remaining work only when whole tasks finish. Borrow unused cores at safe boundaries. Within one round of independent units (selection blocks, hierarchy join batches) the same ratio marks straggler units: a unit whose declared cost is at least `STRAGGLER_RATIO` times the round's upper-median cost starts on a minimum team of its useful width (selection: one thread per 64-sample lane block; joins: one thread per 64 informative samples, within the batch's sample width), capped at `CONTIG_LANE_CORES` and half the allocation, heaviest first, and never grouped with other blocks. A straggler whose cost is at least the round's cost per CPU always takes its team; the others stop before their declared cost exceeds `TEAM_WORK_SHARE` (1/8) of the round's, which bounds the CPU teams can hold through their serial sections (`engine.lanes.minimum_teams`). On a node crowded with its peers a straggler otherwise starts on one CPU and widens only as they finish. Cohorts within one 64-sample block have no teams. Declared costs miss units whose work they understate, so a unit is also widened by what it actually takes (runtime widening, `engine.cpu.PoolSeat.runtime_team`): a running unit that declares a useful team width (`ResourceRequest.width`: a selection chunk its lane team, one thread per 64-sample lane block, a join batch its minimum-team width; a grouped chunk, whose blocks run in turn, may grow to its lane team) becomes a runtime straggler once it has run `RUNTIME_RATIO` (3, above the declared ratio 2: a unit near twice its peers is usually ending) times the upper-median wall of the finished units of its round in its pool (at least `RUNTIME_MIN_FINISHED` = 8 of the latest `RUNTIME_SAMPLE` = 64, and at least `RUNTIME_MIN_SECONDS` = 60 s) while tasks of its lane wait to start. From then on its minimum is a team of its width under the minimum-team caps: at its own boundaries it takes free CPUs and reserves the rest, and a task waiting to start never takes reserved CPUs, so CPUs its peers free go to it first. Runtime teams hold or reserve at most `RUNTIME_CPU_SHARE` (1/4) of the pool (the first team always fits), units deferred to another invocation's claim do not enter the sample, and claims never exceed the lane's total. On a contig failure cancel sibling work and preserve already committed records. These scheduling heuristics affect latency, not graph semantics.

Implementation: [engine/lanes.py](../../haplotype_reconstruction/engine/lanes.py), [engine/cpu.py](../../haplotype_reconstruction/engine/cpu.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(contigs). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="eng-24"></a>
## eng-24 Shared arrays

Share immutable arrays with explicit ownership and attach/detach lifetimes. Copy exact bytes and avoid object-identity scientific cache keys. Clean abandoned shared segments only after verifying the owning process identity and lack of use. A task cannot mutate another task’s shared input. Identical immutable contiguous backing is copied once across live shared bundles and view shapes. Read-only file/shared mappings are borrowed without a second segment, with an independent descriptor pin per live backing. Each bundle owns a reference; releasing the original owner, closing its mapping or unlinking its path cannot revoke another bundle. Writable and private copy-on-write sources retain snapshot copies. Borrowed inputs remain immutable through their last consumer. Expansion-local result values leave after their gather consumes them; original caller task results remain public. `retain_intermediates=True` retains private expansion results for diagnostics. In-flight holds protect sent arrays, dead attachments are unmapped after messages are consumed, and each unpickler clears its memo at payload completion so its bound loader cannot cyclically retain decoded arrays. Explicit transport ownership, rather than attachment resource trackers, owns unlinking.

Implementation: [engine/workers.py](../../haplotype_reconstruction/engine/workers.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(D) copying/attachment for shared bytes plus process-liveness checks at cleanup.

<a id="eng-25"></a>
## eng-25 Memory governor (pressure admission, ledger, trimming)

Admit outer work from measured process-group memory pressure, maintaining queued, running, waiting, suspended and resident states. Nested continuations retain progress guarantees; only running/queued work blocks a forced progress grant. The token, waiter and label tables double under the interprocess lock when full; attached processes remap before their next ledger operation, preserving slot indices and statistics. Initial table sizes are not execution caps. Outer admission adds a soft working-set reservation to measured pressure.
A queued task retains its reservation until it starts. The reservation then decays linearly over five seconds.
Ready-time probes can read the actual sizes of newly published inputs. Outer starts are unrestricted up to 90% projected use. Above that point their spacing increases continuously as headroom vanishes: with p = (projected − 0.9 limit)/(0.1 limit), delay = sample interval × p/(1 − p). Pressure is refreshed at most every half second; paced starts may share a sample, avoiding a second throughput cliff at the onset of pressure. At the measured limit, only a forced drain can start. Recently polled deeper/older waiters have precedence; an ineligible queue head expires after two poll periods, so a request awaiting its affinity or CPU cannot deadlock other ready work. Idle workers release reloadable caches and trim their heaps before replacement; pinned continuations continue to have a progress grant. Flexible buffers may change batch shape only on a proven value-equivalent route; scientific budgets never depend on free memory.

Implementation: [engine/memory.py](../../haplotype_reconstruction/engine/memory.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(tokens). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="eng-26"></a>
## eng-26 Memory stall watchdog

Watch admission progress with the declared polling and stall interval. Reset the baseline when grants/starts/releases, process membership, sustained worker CPU activity (at least 0.05 core) or physical I/O changes, or measurements become unavailable. Coordinator admission polling is excluded from CPU activity; owner CPU counts only while an in-process task is executing. A useful serial or fractional-core worker and physical I/O still reset the baseline. Samples and launch-delay expiry are not progress. At the first sustained idle interval, request executor-side idle-state recovery and allow one further interval; only a second idle interval with no progress can fail. Recovery is requested without taking a potentially stuck ledger lock. Idle-worker maintenance is issued once per task boundary, so pressure alone cannot create a replacement loop that masks a hang. Fail only after the sustained low-activity condition is rechecked. This watchdog diagnoses stalled execution; it is not a scientific timeout that returns partial calls.

Implementation: [engine/memory.py](../../haplotype_reconstruction/engine/memory.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: One bounded process-accounting scan per configured poll while requests wait.

<a id="eng-27"></a>
## eng-27 Kernel cache and warm-up

Derive the kernel cache namespace from the declared code/numerical closure and publish valid cache state even after a later scientific failure. Each host keeps one cache per namespace (code closure, toolchain, code-generation settings and CPU target) that every later or concurrent invocation on that host reuses: each overload is compiled by one process under its compile lock while the others wait and load it, each function's index is saved and seeded under its index lock, and a loaded overload whose signature differs from the requested one is a miss. A run's kernel store seeds a host that lacks the run's kernels. Pruning removes only idle directories created and marked by the package, oldest first. It leaves
unmarked directories alone, including older cache entries. Ordinary worker graphs schedule missing-signature compilation beside unrelated ready work. Each scientific root depends on the missing compile tasks for its numerical modules before it enters or expands; shared callees retain their compile locks. Dependencies cover only the missing functions in that stage’s numerical ownership group, including a general selection task’s context assembly and pedigree/phase painting emissions, rather than every producer reached through record readers or type imports. Application selection rounds consume their separately scheduled context assemblies and wait only for selection, evidence projection and (after the initial round) founder-allele kernels. Context assemblies do not wait for final-role refinement. Cached overloads add no compile tasks or edges. Existing stage dependencies and scientific order are unchanged; there is no whole-graph warm-up barrier. Simulation init, in-process graphs and explicit warm_up callers compile missing signatures eagerly in the specified cost order before scientific execution. Cache presence may save compilation but cannot change the declared supported signatures or numerical policy. Do not fork after activating an incompatible numerical runtime.

Implementation: [engine/kernels.py](../../haplotype_reconstruction/engine/kernels.py), [engine/runtime.py](../../haplotype_reconstruction/engine/runtime.py), [interface/run.py](../../haplotype_reconstruction/interface/run.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: Compilation cost of missing declared signatures; a compatible warm cache avoids this work.

<a id="eng-28"></a>
## eng-28 Kernel manifest and compile audit

**Accretion:** retained with its declared behaviour; see the [accretion register](../developer/accretions.md).

Declare compiled signatures beside kernels and verify the reachable closure against actual supported routes. Audit compilation with explicit runtime hooks, recording missing or undeclared signatures and serial/threaded use. Keep the catalogue generated from declarations. Compile audit is a developer diagnostic, not an environment-controlled scientific mode.

Implementation: [core/kernels.py](../../haplotype_reconstruction/core/kernels.py), [engine/kernels.py](../../haplotype_reconstruction/engine/kernels.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: Linear in declared/audited signatures and code-closure entries.

<a id="eng-30"></a>
## eng-30 Run records, run log, stage timers, published-table hook and status

Record invocation/task timing, progress, errors and provenance outside scientific products. Each task log retains seconds at each claimed CPU count (`thread_seconds`), their time-weighted mean (`threads_mean`), and seconds at one CPU (`threads_one_seconds`). These count allocated CPUs, including claims retained by running children; they do not measure busy native threads. Render tables from checked results on each requested report pass and inspect payload-free completion where supported. Published CSV/VCF/JSON files are outputs only and are never read back as inference inputs. Log verbosity and status polling do not alter a derivation.
When the memory watchdog stops a stalled run, it marks that invocation's record `failed` with the reason. It rewrites the last published record without waiting on any lock. A process killed from outside (for example by the batch system) cannot do this, so its record keeps its last state and update time.

Implementation: [engine/records.py](../../haplotype_reconstruction/engine/records.py), [interface/status.py](../../haplotype_reconstruction/interface/status.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: One bounded record/log update per task or stage boundary; no scientific result scan for ordinary progress.


## Cooperative reconstruction

Concurrent `reconstruct CONFIG --contig C` invocations use the same production
cut through founder refit. Every scientific unit takes a non-blocking claim on
its ordinary identity-keyed result record. Discovery and selection blocks,
assembly batches, refinement components, painting and refit reuse existing
records. Selection context components and founder-completion ranges persist their
complete worker replies in new intermediate records. Small completion and the
expanded completion's final linking/release gather claim the whole product.
Cheap deterministic planning and ordered reply composition can repeat locally.

ClaimBusy returns a deferred attempt, without a result or satisfied dependency.
The scheduler releases the unit's admission token and task CPU seat, runs other
ready work, and retries after five seconds. Resident continuation inputs remain
accounted; an affinity gather is borrowed until its call succeeds, including when
it returns another expansion. A fully busy frontier waits until the next retry
and emits a 30-second heartbeat. There is no early idle exit. Deferred and
expanded attempts contribute CPU/wall/publication costs to run records; completion
counts are distinct from attempt counts. Every graph worker watches its
coordinator's multiprocessing parent sentinel before admission, releasing claims
on coordinator death without PID leases or lock-file deletion.

Only checkpoint records and filesystem locks cross nodes. Worker pools, CPU
shares, memory governors, resident arrays, shared-memory segments and kernel
runtimes belong to each invocation. Each node needs its standalone memory budget.
Scientific identity excludes process count, host and resource assignment.
Physical append order, runtime durations, placement and diagnostic reuse counts
can differ. Scientific functions, unit inputs and gathers' ordering stay unchanged.
Alone, a process meets no competing claim and follows the ordinary computation
or resume branch. With peers, the same ordered gather consumes their ordinary
published records. See the [command guide](../user/quickstart.md#run-one-chromosome-on-multiple-nodes).

Cross-node coherent flock and shared-file visibility are deployment requirements.
Append payload copying and fsync serialize on the container lock. Process death
releases kernel locks, but node-loss reclamation and a live hung filesystem call
are filesystem boundaries; the retry interval is not a takeover lease.
