"""Select an immutable record namespace while sharing unscoped inputs.

The application supplies the affected keys and manifest additions. The physical
container and its append lock remain shared: no arrays are copied and every
namespace retains the ordinary publication and identity checks.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace

from .container import CheckpointFile, _index


def _is_reserved_namespace_key(key: str) -> bool:
    return key == "analysis" or key.startswith("analysis/")


@dataclass(frozen=True)
class StoreLocation(os.PathLike):
    root: str
    namespace: str
    keys: tuple[str, ...]
    manifest_fields: dict
    prefixes: tuple[str, ...] = ()

    def __post_init__(self):
        ns = str(self.namespace)
        if not ns or "/" in ns or "\\" in ns or ns in (".", ".."):
            raise ValueError(f"invalid checkpoint namespace: {self.namespace!r}")

    def __fspath__(self):
        return self.root


class _Names(Mapping):
    def __init__(self, records, file):
        self.records, self.file = records, file

    def __getitem__(self, key):
        key_str = str(key)
        if _is_reserved_namespace_key(key_str):
            raise KeyError(key)
        return self.records[self.file.physical_key(key_str)]

    def __iter__(self):
        for key in self.records:
            if key.startswith(self.file.prefix):
                yield key[len(self.file.prefix) :]
            elif not key.startswith("analysis/") and not self.file.is_scoped(key):
                yield key

    def __len__(self):
        return sum(1 for _ in self)


class NamespacedFile(CheckpointFile):
    """Expose logical keys over the selected namespace and unchanged shared keys."""

    def __init__(self, *args, location: StoreLocation, **kwargs):
        super().__init__(*args, **kwargs)
        ns = str(location.namespace)
        if not ns or "/" in ns or "\\" in ns or ns in (".", ".."):
            raise ValueError(f"invalid checkpoint namespace: {location.namespace!r}")
        self.prefix = "analysis/" + ns + "/"
        self.scoped_keys = frozenset((*location.keys, *location.prefixes))
        self.scoped_prefixes = tuple(prefix + "/" for prefix in location.prefixes)

    def is_scoped(self, key):
        return key in self.scoped_keys or key.startswith(self.scoped_prefixes)

    def physical_key(self, key):
        key_str = str(key)
        if _is_reserved_namespace_key(key_str):
            raise ValueError(f"reserved namespace prefix in checkpoint key: {key!r}")
        return self.prefix + key_str if self.is_scoped(key_str) else key_str

    def info(self, key):
        if _is_reserved_namespace_key(str(key)):
            return None
        return super().info(self.physical_key(key))

    def _lookup_many(self, keys):
        index = _index(self.path)
        with self._refreshed_lock(index):
            names = _Names(index.records, self)
            return {key: names.get(key) for key in keys}

    def _records_snapshot(self, keys=None):
        if keys is not None:
            index = _index(self.path)
            with self._refreshed_lock(index):
                names = _Names(index.records, self)
                return {k: info for k in keys if (info := names.get(k)) is not None}, index.verified
        records, verified = super()._records_snapshot()
        return dict(_Names(records, self)), verified

    def _records(self):
        return self._records_snapshot()[0]

    @contextmanager
    def _append_lock(self):
        with super()._append_lock() as (fd, index):
            yield fd, SimpleNamespace(records=_Names(index.records, self), physical=index)

    def _append(self, fd, index, key, payload, nthreads, clevel):
        return super()._append(fd, index.physical, self.physical_key(key), payload, nthreads, clevel)
