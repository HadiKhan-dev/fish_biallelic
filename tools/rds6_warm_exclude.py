#!/usr/bin/env python3
"""Print a temporary Slurm exclusion option for nodes affected by the RDS-d6 mount incident.

Example (run from a login shell; set SLURM_ACCOUNT and resource options as needed):
    rds6_exclusion=$(python tools/rds6_warm_exclude.py \
        --partitions "${SLURM_PARTITIONS:-icelake-himem,icelake,sapphire}") && \
        sintr ${rds6_exclusion:+"$rds6_exclusion"} -A "${SLURM_ACCOUNT:?set SLURM_ACCOUNT}" \
        -p "${SLURM_PARTITION:-icelake-himem}" -N 1 --ntasks=76 --time=02:00:00 --chdir=/tmp

A single sinfo snapshot excludes cold or flagged CPU nodes. When every queried
node is healthy, stdout is empty and the script exits 0 so chained ``&&`` Slurm
commands continue without an ``--exclude`` option. This does not certify mounts
or prevent a later power cycle while a job waits. Full-node requests can wait
for a warm node to become free. The helper never submits, polls for, cancels or
attaches to jobs. Keep initial workdirs/logs off RDS-d6.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Sequence

PARTITIONS = "icelake-himem,icelake,sapphire"
DEFAULT_TIMEOUT = 30.0


def node_sets(snapshot: str) -> tuple[set[str], set[str]]:
    """Classify actual sinfo long states, retaining only unflagged warm nodes."""
    warm: set[str] = set()
    excluded: set[str] = set()
    for line in snapshot.splitlines():
        if not line.strip():
            continue
        node, state = (field.strip() for field in line.split("|", 1))
        if not node:
            continue
        if state.lower() in {"idle", "mixed", "allocated"}:
            warm.add(node)
        else:
            excluded.add(node)
    return warm - excluded, excluded


def _build_parser() -> argparse.ArgumentParser:
    default_partitions = os.environ.get("RDS6_PARTITIONS", os.environ.get("SLURM_PARTITIONS", PARTITIONS))
    default_timeout = float(os.environ.get("RDS6_SINFO_TIMEOUT") or DEFAULT_TIMEOUT)
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--partitions",
        default=default_partitions,
        help="Comma-separated Slurm partitions to query (env: RDS6_PARTITIONS or SLURM_PARTITIONS; empty queries all).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=default_timeout,
        help="Seconds to wait for sinfo before failing (env: RDS6_SINFO_TIMEOUT).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    command = ["sinfo", "--noheader", "--Node", "--Format=NodeList:0|,StateComplete:0"]
    if args.partitions:
        command.insert(3, f"--partition={args.partitions}")
    try:
        snapshot = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=args.timeout,
        ).stdout
        warm, excluded = node_sets(snapshot)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        sys.stderr.write(f"Cannot select warm nodes: {error}\n")
        return 1
    if not warm:
        sys.stderr.write("No eligible powered-up CPU nodes; no submission option generated.\n")
        return 1
    if not excluded:
        sys.stderr.write("No cold/flagged CPU nodes; no exclusion option is needed.\n")
        sys.stdout.write("")
        return 0
    sys.stderr.write(
        f"Snapshot: {len(warm)} warm nodes; {len(excluded)} excluded cold/flagged nodes. "
        "Mounts are not certified; full-node requests can wait.\n"
    )
    sys.stdout.write("--exclude=" + ",".join(sorted(excluded)) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
