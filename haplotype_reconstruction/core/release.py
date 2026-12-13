"""Checkpoint layout compatibility floor and package writer release label."""

from __future__ import annotations

import importlib

CHECKPOINT_LAYOUT = "4.15"
CURRENT_RELEASE = CHECKPOINT_LAYOUT
_VERSION_MODULE = f"{(__package__ or 'haplotype_reconstruction').split('.', 1)[0]}._version"


def writer_release() -> str:
    """The package release label written to provenance records, manifests and VCF headers.

    Loaded dynamically through ``importlib`` so ``_version`` stays outside static scientific
    dependency closures and package layer imports.
    """
    return str(importlib.import_module(_VERSION_MODULE).__version__)
