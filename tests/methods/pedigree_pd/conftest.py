"""Register the page-local builders module for pedigree_pd method tests."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

# The page-local builders, registered under a name no other test folder uses (test modules import
# ``pedigree_pd_builders``; a bare ``_builders`` could collide with another folder's in one process).
if "pedigree_pd_builders" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("pedigree_pd_builders", Path(__file__).with_name("_builders.py"))
    assert _spec is not None and _spec.loader is not None
    _module = importlib.util.module_from_spec(_spec)
    sys.modules["pedigree_pd_builders"] = _module
    _spec.loader.exec_module(_module)
