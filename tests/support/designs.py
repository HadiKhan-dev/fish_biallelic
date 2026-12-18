"""Designs of the shared simulated runs (see runs.py): what each simulates and which command sequence builds it.

Every design is a coalescent count-mode simulation made like `haplotypes example` (three founders, cohorts of
20/30/30, the example preset), resized and with optional setting overrides. The pedigree needs at least five Morgans
of working map to be assessable (5 cM/Mb default rate), so designs that check the pedigree carry >= 100 Mb in total.

Step sequences (all through the real command line, real pools and checkpoints):
- ``run``: `haplotypes run`, then `haplotypes evaluate`.
- ``scatter``: the documented step commands (docs/examples/Snakefile): init, evidence per contig, relatedness,
  reconstruct per contig, calibrate, reconstruct per contig, pedigree, phase per contig, report.
- ``resume``: `run --stop-after relatedness`, `run --stop-after discovery`, `run --stop-after painting`, then `run`
  to completion: every documented clean stop followed by a resume.
- ``cores2``: `run --cores 2` (thread- and worker-count invariance against a wide run).
- ``serial``: `run --serial` (one contig at a time).
- ``copy``: `run --stop-after painting` into `first/`, `copy --through selection` of it, then `run` on the copy.
- ``swap``: `observations`, REF/ALT swap of `observations.bcf`, then two VCF-route runs (`orig/` and `swap/`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Design:
    name: str
    contigs: int
    length_bp: int
    sites: int
    seed: int = 400
    preset: str = "example_coalescent"
    settings: dict = field(default_factory=dict)  # dotted setting -> value, applied over the preset
    steps: str = "run"
    cost: float = 1.0  # relative build cost, for splitting cores between concurrent builds

    def spec(self) -> dict:
        return asdict(self)

    def config(self, directory: Path) -> Path:
        """Write this design's checked configuration into `directory` (as `haplotypes example` does)."""
        import tomllib
        from importlib import resources

        from haplotype_reconstruction.interface.settings.load import load_settings, write_settings
        from haplotype_reconstruction.simulation.parameters import EXAMPLE_COHORTS, EXAMPLE_DEPTH

        names = [f"chr{i + 1}" for i in range(self.contigs)]
        presets = resources.files("haplotype_reconstruction.interface.settings").joinpath("presets")
        mapping = tomllib.loads(presets.joinpath("example_coalescent.toml").read_text())
        if self.preset != "example_coalescent":
            _merge(mapping, tomllib.loads(presets.joinpath(f"{self.preset}.toml").read_text()))
        mapping.update(run={"output": str(directory / "run")}, input={"kind": "simulation", "contigs": names})
        mapping["simulation"].update(
            seed=self.seed,
            depth=EXAMPLE_DEPTH,
            cohorts=list(EXAMPLE_COHORTS),
            genome={"contigs": names, "length_bp": self.length_bp},
            sites={"count": self.sites},
        )
        for dotted, value in self.settings.items():
            *sections, key = dotted.split(".")
            target = mapping
            for section in sections:
                target = target.setdefault(section, {})
            target[key] = value
        return write_settings(load_settings(options=mapping), directory / "simulation.toml")

    def build(self, directory: Path, *, cores: int, scratch: Path, cancel=None) -> list:
        import inspect

        from .runs import DEFAULT_GRACE_SECONDS, BuildCancelled, CancelScope, cli

        if cancel is not None and cancel.cancelled:
            raise BuildCancelled(f"build of {self.name} cancelled before start")

        try:
            cli_params = inspect.signature(cli).parameters
            cli_accepts_cancel = "cancel" in cli_params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in cli_params.values()
            )
        except (TypeError, ValueError):
            cli_accepts_cancel = True

        def run_cli(arguments, *, log, cwd, timeout, scope):
            if scope is not None and scope.cancelled:
                raise BuildCancelled(f"`{' '.join(map(str, arguments[:1]))}` cancelled before start")
            if scope is None or not cli_accepts_cancel:
                return cli(arguments, log=log, cwd=cwd, timeout=timeout)
            return cli(arguments, log=log, cwd=cwd, timeout=timeout, cancel=scope)

        config = self.config(directory)
        run = directory / "run"
        log = directory / "build.log"
        common = ["--cores", cores, "--scratch", scratch]
        steps = []

        def step(*arguments, timeout=3600):
            seconds = run_cli(arguments, log=log, cwd=directory, timeout=timeout, scope=cancel)
            steps.append(dict(command=" ".join(map(str, arguments[:1])), seconds=seconds))

        names = [f"chr{i + 1}" for i in range(self.contigs)]
        if self.steps == "run":
            step("run", config, *common)
        elif self.steps == "cores2":
            step("run", config, "--cores", 2, "--scratch", scratch)
        elif self.steps == "serial":
            step("run", config, *common, "--serial")
        elif self.steps == "resume":
            for stop in ("relatedness", "discovery", "painting"):
                step("run", config, *common, "--stop-after", stop)
            step("run", config, *common)
        elif self.steps == "copy":
            first = directory / "first"
            step("run", config, "--output", first, *common, "--stop-after", "painting")
            step("copy", first, run, "--through", "selection", "--cores", cores)
            step("run", run / "config.toml", *common)
        elif self.steps == "scatter":
            # Omit --checkpoints so config.toml keeps the default relative OUTPUT/checkpoints across atomic rename.
            # Run independent per-contig scatter steps concurrently across contigs, separated by the run-wide barriers,
            # while bounding the sum of live per-contig `--cores` to the build's CPU grant.
            import queue
            from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed

            common_scatter = ["--scratch", scratch, "--cores", cores]
            workers = max(1, min(cores, len(names)))
            base, rem = divmod(cores, workers)

            def parallel_contigs(cmd):
                if not names:
                    return
                if cancel is not None and cancel.cancelled:
                    raise BuildCancelled(f"{cmd} cancelled before start")
                local_cancel = CancelScope(
                    parent=cancel,
                    grace_seconds=DEFAULT_GRACE_SECONDS if cancel is None else cancel.grace_seconds,
                )
                tokens: queue.Queue[int] = queue.Queue()
                for index in range(workers):
                    tokens.put(base + (1 if index < rem else 0))

                def run_contig(contig: str) -> tuple[str, float]:
                    if local_cancel.cancelled:
                        raise BuildCancelled(f"{cmd}:{contig} cancelled before start")
                    share = tokens.get()
                    try:
                        if local_cancel.cancelled:
                            raise BuildCancelled(f"{cmd}:{contig} cancelled before start")
                        seconds = run_cli(
                            (cmd, config, "--contig", contig, "--scratch", scratch, "--cores", share),
                            log=directory / f"build.{cmd}.{contig}.log",
                            cwd=directory,
                            timeout=3600,
                            scope=local_cancel,
                        )
                        return contig, seconds
                    except BaseException as exc:
                        if not isinstance(exc, BuildCancelled):
                            local_cancel.cancel()
                        raise
                    finally:
                        tokens.put(share)

                results: dict[str, float] = {}
                first_error: BaseException | None = None
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futs = {pool.submit(run_contig, c): c for c in names}
                    try:
                        for fut in as_completed(futs):
                            try:
                                contig, seconds = fut.result()
                                results[contig] = seconds
                            except CancelledError:
                                pass
                            except BuildCancelled as err:
                                if first_error is None:
                                    first_error = err
                                local_cancel.cancel()
                                for pending in futs:
                                    pending.cancel()
                            except BaseException as err:
                                if first_error is None or isinstance(first_error, BuildCancelled):
                                    first_error = err
                                local_cancel.cancel()
                                for pending in futs:
                                    pending.cancel()
                    except BaseException:
                        local_cancel.cancel()
                        for pending in futs:
                            pending.cancel()
                        raise
                if first_error is not None:
                    raise first_error
                if local_cancel.cancelled:
                    raise BuildCancelled(f"{cmd} cancelled")
                for c in names:
                    steps.append(dict(command=f"{cmd}:{c}", seconds=results[c]))

            step("init", config, *common_scatter)
            parallel_contigs("evidence")
            step("relatedness", config, *common_scatter)
            parallel_contigs("reconstruct")
            step("calibrate", config, *common_scatter)
            parallel_contigs("reconstruct")
            step("pedigree", config, *common_scatter)
            parallel_contigs("phase")
            step("report", config, *common_scatter)
        elif self.steps == "swap":
            import time
            from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed

            from .swap import swap_bcf

            obs_dir = directory / "obs"
            swapped_dir = directory / "obs_swapped"
            step("observations", config, "--output", obs_dir, "--cores", cores)
            if cancel is not None and cancel.cancelled:
                raise BuildCancelled("swap cancelled before swap_bcf")
            t0 = time.perf_counter()
            swap_bcf(obs_dir / "observations.bcf", swapped_dir / "observations.bcf")
            steps.append(dict(command="swap_bcf", seconds=time.perf_counter() - t0))

            def run_twin(twin: str, bcf: Path, twin_cores: int, scope) -> tuple[str, dict]:
                try:
                    seconds = run_cli(
                        (
                            "run", obs_dir / "inference.toml",
                            "--vcf", bcf,
                            "--output", directory / twin,
                            "--scratch", scratch,
                            "--cores", twin_cores,
                        ),
                        log=directory / f"build.{twin}.log",
                        cwd=directory,
                        timeout=3600,
                        scope=scope,
                    )
                    return twin, dict(command=f"run:{twin}", seconds=seconds)
                except BaseException as exc:
                    if scope is not None and not isinstance(exc, BuildCancelled):
                        scope.cancel()
                    raise

            if cores >= 2:
                half = cores // 2
                shares = (("orig", obs_dir / "observations.bcf", cores - half),
                          ("swap", swapped_dir / "observations.bcf", half))
                local_cancel = CancelScope(
                    parent=cancel,
                    grace_seconds=DEFAULT_GRACE_SECONDS if cancel is None else cancel.grace_seconds,
                )
                results: dict[str, dict] = {}
                first_error: BaseException | None = None
                with ThreadPoolExecutor(max_workers=2) as pool:
                    futs = {
                        pool.submit(run_twin, twin, bcf, share, local_cancel): twin
                        for twin, bcf, share in shares
                    }
                    try:
                        for fut in as_completed(futs):
                            try:
                                twin, record = fut.result()
                                results[twin] = record
                            except CancelledError:
                                pass
                            except BuildCancelled as err:
                                if first_error is None:
                                    first_error = err
                                local_cancel.cancel()
                                for pending in futs:
                                    pending.cancel()
                            except BaseException as err:
                                if first_error is None or isinstance(first_error, BuildCancelled):
                                    first_error = err
                                local_cancel.cancel()
                                for pending in futs:
                                    pending.cancel()
                    except BaseException:
                        local_cancel.cancel()
                        for pending in futs:
                            pending.cancel()
                        raise
                if first_error is not None:
                    raise first_error
                if local_cancel.cancelled:
                    raise BuildCancelled("swap twins cancelled")
                for twin in ("orig", "swap"):
                    steps.append(results[twin])
            else:
                steps.append(run_twin("orig", obs_dir / "observations.bcf", 1, cancel)[1])
                steps.append(run_twin("swap", swapped_dir / "observations.bcf", 1, cancel)[1])
        else:
            raise ValueError(f"unknown steps {self.steps!r}")
        if self.steps in ("run", "serial", "cores2"):
            step("evaluate", run, "--cores", cores)
        return steps


def _merge(base: dict, extra: dict) -> None:
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value


# The equivalence family shares one simulated input (same design apart from how it is run) and is compared record
# for record against `equiv`.
_EQUIV = dict(contigs=3, length_bp=35_000_000, sites=500)

DESIGNS = {
    # Main known-truth design (d6x25_1500; seed 404 -> 604 in 4.45 after A34-P02 draw_sites RNG shift): every stage, 120/120 true pedigree edges, 0 false, ~99.2% phased.
    "core": Design("core", contigs=6, length_bp=25_000_000, sites=1500, seed=604, cost=3.0),
    # ~1x depth, the supported floor, sized so pedigree is assessable (4 x 30 Mb = 6 M; seed 401 -> 501 in 4.45).
    "lowdepth": Design("lowdepth", contigs=4, length_bp=30_000_000, sites=1500, seed=501,
                       settings={"simulation.depth": 1.0}, cost=2.5),
    # Long reads (foreign-read class, read sharing, pedigree assessable; seed 402 -> 502 in 4.45).
    "longread": Design("longread", contigs=4, length_bp=30_000_000, sites=1500, seed=502, preset="long_read_cohort",
                       cost=2.5),
    # Unsampled parents (~65% observed): exercises missing-parent states, sibling guard & a second-parent set (seed 405 -> 905 in 4.45).
    "structure": Design("structure", contigs=4, length_bp=30_000_000, sites=1500, seed=905,
                        settings={"simulation.observed_fraction": 0.65}, cost=2.5),
    "equiv": Design("equiv", **_EQUIV),
    "equiv_scatter": Design("equiv_scatter", **_EQUIV, steps="scatter", cost=4.5),
    "equiv_resume": Design("equiv_resume", **_EQUIV, steps="resume", cost=1.5),
    "equiv_cores2": Design("equiv_cores2", **_EQUIV, steps="cores2", cost=3.0),
    "equiv_serial": Design("equiv_serial", **_EQUIV, steps="serial"),
    "equiv_copy": Design("equiv_copy", **_EQUIV, steps="copy", cost=1.5),
    # Standing REF/ALT swap test: biased short reads through observations -> swap -> two VCF-route runs.
    # 2 x 65 Mb = 6.50 nominal Morgans keeps the pedigree in the assessable low_material regime (~5.7 informative Morgans);
    # 1100 sites/contig meets site_quality.minimum_calibration_sites (1000) so site QC runs on every contig.
    "swap": Design(
        "swap",
        contigs=2,
        length_bp=65_000_000,
        sites=1100,
        seed=406,
        preset="short_read_cohort",
        settings={
            "simulation.reads.library_error_sigma": 0.35,
            "quality.site_filter": "on",
            "quality.sample_filter": "on",
        },
        steps="swap",
        cost=1.5,
    ),
}
