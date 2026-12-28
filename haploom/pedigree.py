"""Private, parent-before-child tables for simulated crosses."""

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import chain, count
from pathlib import Path

from .molecules import _profile


def _aliases(private_ids, n):
    """Use one free prefix so private names cannot leave gaps in public row numbers."""
    occupied = {name.partition("_")[0] for name in private_ids}
    prefix = next(f"S{i}" for i in count() if f"S{i}" not in occupied)
    return tuple(f"{prefix}_{i}" for i in range(1, n + 1))


@dataclass(frozen=True)
class Pedigree:
    """Private table order, with stock names (or empty strings) aligned to founders."""

    founders: tuple[str, ...]
    stocks: tuple[str, ...]
    offspring: tuple[tuple[str, str, str], ...]
    observed: tuple[str, ...]

    def design(self, founders, depth) -> dict:
        """Bind supplied genomes and read depths to the table for simulate_cross.

        Map the founder IDs exactly to binary [site, copy] allele pairs. Supply
        a common mean depth or list of libraries, or map every observed ID
        to its own such value. Return keyword arguments with neutral public
        sample IDs. Genomes and libraries are shared with the caller, read only.
        Mismatched IDs and invalid depths raise ValueError.
        """
        if not isinstance(founders, Mapping) or set(founders) != set(self.founders):
            raise ValueError("founders must match the pedigree founder IDs exactly")
        keyed = isinstance(depth, Mapping)
        if keyed and set(depth) != set(self.observed):
            raise ValueError("depth keys must match the observed IDs exactly")
        try:
            for value in (depth.values() if keyed else (depth,)):
                _profile(value)
        except OverflowError as exc:
            raise ValueError("depth outside the supported range") from exc

        children = (child for child, _, _ in self.offspring)
        aliases = _aliases(chain(self.founders, children), len(self.observed))
        observed = tuple(
            (person, alias, depth[person] if keyed else depth)
            for person, alias in zip(self.observed, aliases, strict=True)
        )
        ordered = {person: founders[person] for person in self.founders}
        return dict(founders=ordered, offspring=self.offspring, observed=observed)


def read_pedigree(path: str | Path) -> Pedigree:
    """Read a UTF-8 TSV, preserving row order and parent1, parent2 copy order.

    Require sample, parent1, parent2, observed, sex and generation in any
    order. Ignore descriptive columns, including sex and generation. Only
    founders may have a stock. Mark at least one observed row
    with 1 or true, all others with 0 or false. Invalid tables raise ValueError.
    Work is linear in input size. Storage is linear in the private pedigree.
    """
    founders, stocks, offspring, observed = [], [], [], []
    seen = set()
    with Path(path).open(encoding="utf-8-sig") as source:
        lines = ((n, line) for n, line in enumerate(source, 1) if line.strip())
        _, header = next(lines, (0, ""))
        if not header:
            raise ValueError(f"{path}: empty pedigree table")
        columns = [name.strip() for name in header.split("\t")]
        required = {"sample", "parent1", "parent2", "observed", "sex", "generation"}
        missing = required.difference(columns)
        if missing:
            raise ValueError(f"{path}: missing pedigree columns {', '.join(sorted(missing))}")
        if len(set(columns)) != len(columns):
            raise ValueError(f"{path}: duplicate pedigree column")

        # Both parents must occur in the prefix already read. Keep trailing
        # empty fields optional, including a final stock or parent column.
        for number, line in lines:
            fields = line.split("\t")
            if len(fields) > len(columns):
                raise ValueError(f"{path}:{number}: more fields than pedigree columns")
            row = dict(zip(columns, map(str.strip, fields), strict=False))
            sample = row.get("sample", "")
            first, second = row.get("parent1", ""), row.get("parent2", "")
            stock = row.get("stock", "")
            flag = row.get("observed", "").lower()
            if not sample or sample in seen:
                raise ValueError(f"{path}:{number}: expected a unique nonempty sample ID")
            if not first and not second:
                if offspring:
                    raise ValueError(f"{path}:{number}: founders must precede all offspring")
                founders.append(sample)
                stocks.append(stock)
            else:
                if first == second or first not in seen or second not in seen:
                    raise ValueError(f"{path}:{number}: expected two distinct earlier parents")
                if stock:
                    raise ValueError(f"{path}:{number}: only founders may have a stock")
                offspring.append((sample, first, second))
            if flag in ("1", "true"):
                observed.append(sample)
            elif flag not in ("0", "false"):
                raise ValueError(f"{path}:{number}: observed must be 0, 1, false or true")
            seen.add(sample)

    if not observed:
        raise ValueError(f"{path}: observe at least one individual")
    return Pedigree(tuple(founders), tuple(stocks), tuple(offspring), tuple(observed))
