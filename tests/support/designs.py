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

    def build(self, directory: Path, *, cores: int, scratch: Path) -> list:
        from .runs import cli

        config = self.config(directory)
        run = directory / "run"
        log = directory / "build.log"
        common = ["--cores", cores, "--scratch", scratch]
        steps = []

        def step(*arguments, timeout=3600):
            steps.append(dict(command=" ".join(map(str, arguments[:1])), seconds=cli(arguments, log=log, cwd=directory,
                                                                                    timeout=timeout)))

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
        elif self.steps == "scatter":
            # Omit --checkpoints so config.toml keeps the default relative OUTPUT/checkpoints across atomic rename.
            # Run independent per-contig scatter steps concurrently across contigs, separated by the run-wide barriers.
            from concurrent.futures import ThreadPoolExecutor

            common_scatter = ["--scratch", scratch, "--cores", cores]
            per_contig = max(1, cores // max(1, len(names)))
            contig_args = ["--scratch", scratch, "--cores", per_contig]

            def parallel_contigs(cmd):
                with ThreadPoolExecutor(max_workers=len(names)) as pool:
                    futs = [
                        (c, pool.submit(cli, (cmd, config, "--contig", c, *contig_args),
                                        log=directory / f"build.{cmd}.{c}.log", cwd=directory, timeout=3600))
                        for c in names
                    ]
                    for c, fut in futs:
                        steps.append(dict(command=f"{cmd}:{c}", seconds=fut.result()))

            step("init", config, *common_scatter)
            parallel_contigs("evidence")
            step("relatedness", config, *common_scatter)
            parallel_contigs("reconstruct")
            step("calibrate", config, *common_scatter)
            parallel_contigs("reconstruct")
            step("pedigree", config, *common_scatter)
            parallel_contigs("phase")
            step("report", config, *common_scatter)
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
    # Main known-truth design (from probe2 d6x25_1500_s404): every stage, 116/120 true Tier B edges, 0 false, ~79% phased.
    "core": Design("core", contigs=6, length_bp=25_000_000, sites=1500, seed=404, cost=3.0),
    # ~1x depth, the supported floor, sized so pedigree is assessable (4 x 30 Mb = 6 M).
    "lowdepth": Design("lowdepth", contigs=4, length_bp=30_000_000, sites=1500, seed=401,
                       settings={"simulation.depth": 1.0}, cost=2.5),
    # Long reads (foreign-read class, read sharing, pedigree assessable).
    "longread": Design("longread", contigs=4, length_bp=30_000_000, sites=1500, seed=402, preset="long_read_cohort",
                       cost=2.5),
    # Unsampled parents (~65% observed): exercises missing-parent states and the sibling guard.
    "structure": Design("structure", contigs=4, length_bp=30_000_000, sites=1500, seed=405,
                        settings={"simulation.observed_fraction": 0.65}, cost=2.5),
    "equiv": Design("equiv", **_EQUIV),
    "equiv_scatter": Design("equiv_scatter", **_EQUIV, steps="scatter", cost=4.5),
    "equiv_resume": Design("equiv_resume", **_EQUIV, steps="resume", cost=1.5),
    "equiv_cores2": Design("equiv_cores2", **_EQUIV, steps="cores2", cost=3.0),
    "equiv_serial": Design("equiv_serial", **_EQUIV, steps="serial"),
}
