"""Local panel selection (docs/methods/selection.md) unit tests: page-local builders.

The builders module is registered as ``selection_ls_builders`` (a bare ``_builders`` could collide with another
folder's module in one process); test modules import it by that name.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

if "selection_ls_builders" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("selection_ls_builders", Path(__file__).with_name("_builders.py"))
    _module = importlib.util.module_from_spec(_spec)
    sys.modules["selection_ls_builders"] = _module
    _spec.loader.exec_module(_module)
