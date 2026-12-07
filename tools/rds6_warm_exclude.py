#!/usr/bin/env python3
"""Print a temporary Slurm exclusion option for the CSD3 RDS-d6 mount incident.

Example (run from a login shell; replace the resource options as needed):
    rds6_exclusion=$(python /home/ahk39/rds/rds/projects/haplotype_reconstruction/tools/rds6_warm_exclude.py) && \
        sintr "$rds6_exclusion" -A DURBIN-SL4-CPU -p icelake-himem \
        -N 1 --ntasks=76 --time=02:00:00 --chdir=/tmp

A single sinfo snapshot excludes cold or flagged CPU nodes. This does not
certify mounts or prevent a later power cycle while a job waits. Full-node
requests can wait for a warm node to become free. The helper never submits,
polls for, cancels or attaches to jobs. Keep initial workdirs/logs off RDS-d6.
"""

import subprocess
import sys


PARTITIONS = "icelake-himem,icelake,sapphire"


def node_sets(snapshot):
    """Classify actual sinfo long states, retaining only unflagged warm nodes."""
    warm = set()
    excluded = set()
    for line in snapshot.splitlines():
        node, state = (field.strip() for field in line.split("|", 1))
        if state.lower() in {"idle", "mixed", "allocated"}:
            warm.add(node)
        else:
            excluded.add(node)
    return warm - excluded, excluded


def main():
    if len(sys.argv) > 1:
        print(__doc__, file=sys.stderr)
        return 0 if sys.argv[1:] in (["-h"], ["--help"]) else 2
    try:
        snapshot = subprocess.run(
            ["sinfo", "--noheader", "--Node", f"--partition={PARTITIONS}",
             "--Format=NodeList:0|,StateComplete:0"],
            check=True, capture_output=True, text=True, timeout=30,
        ).stdout
        warm, excluded = node_sets(snapshot)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"Cannot select warm nodes: {error}", file=sys.stderr)
        return 1
    if not warm:
        print("No eligible powered-up CPU nodes; no submission option generated.",
              file=sys.stderr)
        return 1
    if not excluded:
        print("No cold/flagged CPU nodes; no exclusion option is needed.", file=sys.stderr)
        return 1
    print(f"Snapshot: {len(warm)} warm nodes; {len(excluded)} excluded cold/flagged nodes. "
          "Mounts are not certified; full-node requests can wait.", file=sys.stderr)
    print("--exclude=" + ",".join(sorted(excluded)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
