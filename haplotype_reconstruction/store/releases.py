"""Identify compatible stored runs and exports before decoding their contents."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..core.release import CHECKPOINT_LAYOUT, CURRENT_RELEASE, writer_release

__all__ = [
    "CHECKPOINT_LAYOUT",
    "CURRENT_RELEASE",
    "writer_release",
    "is_compatible_release",
    "unsupported_release",
    "require_current_release",
    "check_directory_release",
]

if TYPE_CHECKING:
    from .container import CheckpointMismatch

_INT = r"(?:0|[1-9][0-9]*)"
_RELEASE_RE = re.compile(
    rf"\A(?P<major>{_INT})\.(?P<minor>{_INT})(?:\.(?P<patch>{_INT}))?"
    rf"(?:(?P<pre_l>a|b|rc)(?P<pre_n>{_INT}))?"
    rf"(?:\.post(?P<post_n>{_INT}))?"
    rf"(?:\.dev(?P<dev_n>{_INT}))?"
    rf"(?:\+(?P<local>[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*))?\Z"
)
_LOCAL_SPLIT_RE = re.compile(r"[._-]")
_PRE_RANK = {"a": 0, "b": 1, "rc": 2}


def _parse_release(
    value: Any,
) -> tuple[int, int, int, tuple[int, int], tuple[int, int], tuple[int, int], tuple[tuple[int, int | str], ...]] | None:
    """Parse a PEP 440 major.minor[.patch][a|b|rcN][.postN][.devN][+local] label into an ordered key, or None."""
    if not isinstance(value, str):
        return None
    match = _RELEASE_RE.fullmatch(value)
    if match is None:
        return None
    major = int(match.group("major"))
    minor = int(match.group("minor"))
    patch = int(match.group("patch")) if match.group("patch") is not None else 0
    pre_l = match.group("pre_l")
    post_n = match.group("post_n")
    dev_n = match.group("dev_n")
    local_raw = match.group("local")

    # PEP 440 ordering within a release segment:
    # final-dev (-1) < a (0) < b (1) < rc (2) < final/post (3); no-post (-1) < postN (0, N);
    # devN (0, N) < non-dev (1, 0); no-local () < local segments (integer > alphanumeric).
    if pre_l is None and post_n is None and dev_n is not None:
        pre_key = (-1, 0)
    elif pre_l is not None:
        pre_key = (_PRE_RANK[pre_l], int(match.group("pre_n")))
    else:
        pre_key = (3, 0)
    post_key = (-1, 0) if post_n is None else (0, int(post_n))
    dev_key = (1, 0) if dev_n is None else (0, int(dev_n))
    local_key: tuple[tuple[int, int | str], ...] = ()
    if local_raw is not None:
        local_key = tuple(
            (1, int(part)) if part.isascii() and part.isdigit() else (0, part.lower())
            for part in _LOCAL_SPLIT_RE.split(local_raw)
        )
    return (major, minor, patch, pre_key, post_key, dev_key, local_key)


def is_compatible_release(release: Any) -> bool:
    """Whether ``release`` is accepted by this package (current writer or PEP 440 floor..current on the same major)."""
    if not isinstance(release, str):
        return False
    current_label = writer_release()
    if release == current_label:
        return True
    parsed = _parse_release(release)
    floor = _parse_release(CHECKPOINT_LAYOUT)
    current = _parse_release(current_label)
    if parsed is None or floor is None or current is None:
        return False
    return parsed[0] == floor[0] == current[0] and floor <= parsed <= current


def unsupported_release(path: Any, release: Any = None) -> CheckpointMismatch:
    """One actionable refusal, preserving recorded provenance without guessing missing versions."""
    from .container import CheckpointMismatch

    if release is None or isinstance(release, (int, float, bool)):
        writer = "an earlier release (exact writer release not recorded)"
        if release is not None:
            writer += f" [checkpoint layout {release!r}]"
    else:
        writer = f"release {release}"
    return CheckpointMismatch(
        f"{path}: written by {writer}; it must be re-run with {writer_release()} in a new output root"
    )


def require_current_release(document: Mapping[str, Any], path: Any) -> None:
    """Require a compatible writer release, independently of a record's payload schema."""
    release = document.get("release")
    if not is_compatible_release(release):
        raise unsupported_release(path, release)


def check_directory_release(directory: Path) -> None:
    """Inspect only export/invocation provenance before routing a run or loading settings."""
    manifest = directory / "manifest.json"
    if manifest.is_file():
        require_current_release(json.loads(manifest.read_text()), manifest)
    for path in sorted((directory / "run_records").glob("*.json")):
        document = json.loads(path.read_text())
        require_current_release(document, path)
        if document.get("schema") != "run-record-v5":
            raise unsupported_release(path, document.get("release"))
    checkpoints = directory / "checkpoints"
    if checkpoints.is_dir():
        from .store import CheckpointStore

        CheckpointStore(checkpoints).check_layout()
