"""Open a task's checked reader and its separate writable store capability."""

from __future__ import annotations

from ...engine.cpu import TASK_THREADS
from .protocol import ProductInputs


def task_inputs(root):
    """Use the task's live decoder share for reading and publishing."""
    reader = ProductInputs(root, nthreads=TASK_THREADS)
    return reader, reader._store


def required_product(reader, adapter, product, contig):
    """Read a required product through its independently checked request."""
    request = reader.request(adapter, product, contig)
    return reader.require(request, contig)
