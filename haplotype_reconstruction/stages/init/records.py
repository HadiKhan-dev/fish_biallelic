"""Derive the initialized configuration publication from the bound manifest fields."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ...core.digest import json_digest

if TYPE_CHECKING:
    from ..record_support import RecordReader

KEY = "configuration/resolved"
SCHEMA = 1


def Reader(identity_digest: str, *, key: str = KEY, schema: int = SCHEMA) -> RecordReader[dict[str, Any]]:
    """Schema-checked RecordReader for the bound resolved configuration record."""
    from ..record_support import dict_reader

    return dict_reader(identity_digest, key, schema=schema)


def identity(scientific):
    """Hash the canonical scientific init document independently of invocation metadata."""
    return json_digest(scientific)


def expected(manifest, resolved):
    """Bind only the scientific configuration fields initialized by resolve."""
    return identity({key: manifest[key] for key in resolved.manifest()})
