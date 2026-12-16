"""One ordered selection of configured contigs for the final analysis.

Evidence, relatedness and reconstruction retain the configured axis. Only the
final analysis uses the included axis; exclusions never alter sample eligibility.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from ..core.digest import json_digest
from ..core.errors import SettingsError


@dataclass(frozen=True)
class AnalysisContigs:
    configured: tuple[str, ...]
    excluded: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.configured, (str, bytes)):
            raise SettingsError("configured contigs must be a sequence of contig names, not a string")
        configured = tuple(self.configured)
        if not configured:
            raise SettingsError("configured contigs must be non-empty")
        if any(not isinstance(c, str) or not c.strip() for c in configured):
            raise SettingsError("configured contig names must be non-empty strings")
        if len(set(configured)) != len(configured):
            raise SettingsError("configured contigs must not contain duplicates")
        object.__setattr__(self, "configured", configured)
        if isinstance(self.excluded, (str, bytes)):
            raise SettingsError("excluded contigs must be a sequence of contig names, not a string")
        excluded = tuple(self.excluded)
        excluded_set = frozenset(excluded)
        configured_set = frozenset(configured)
        unknown = excluded_set - configured_set
        if unknown:
            raise SettingsError(
                f"unknown excluded contigs: {', '.join(sorted(unknown))}; "
                f"configured contigs: {', '.join(configured)}"
            )
        if excluded_set == configured_set:
            raise SettingsError("exclude_contigs excludes every configured contig; at least one contig must remain")
        # Exclusion is a set; retain the configured order for axes and identities.
        object.__setattr__(self, "excluded", tuple(c for c in configured if c in excluded_set))

    @cached_property
    def included(self) -> tuple[str, ...]:
        if not self.excluded:
            return self.configured
        excluded_set = frozenset(self.excluded)
        return tuple(c for c in self.configured if c not in excluded_set)

    @property
    def namespace(self) -> str:
        return "" if not self.excluded else json_digest(dict(included_contigs=self.included))

    @property
    def identity_inputs(self) -> dict:
        """Empty selection adds no scientific parameter to existing derivations."""
        return {} if not self.excluded else dict(included_contigs=self.included)

    def document(self) -> dict:
        return dict(configured_contigs=self.configured, included_contigs=self.included, excluded_contigs=self.excluded)

    @classmethod
    def from_manifest(cls, manifest: Mapping[str, Any]) -> AnalysisContigs:
        return cls(tuple(manifest["contigs"]), tuple(manifest.get("analysis", {}).get("excluded_contigs", ())))
