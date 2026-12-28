"""Advisory ownership on shared storage. Hold the same inode until release."""

import fcntl
import os
import stat
from contextlib import contextmanager
from pathlib import Path


_LOCK = ".haploom.lock"


def _lock(file, *, shared=False):
    """Take one regular file claim without blocking. Its owner closes it."""
    mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
    fcntl.flock(file, mode | fcntl.LOCK_NB)


@contextmanager
def _claim(root):
    """Keep a stable inode. Directory flock can be host-local on shared storage."""
    path = Path(root) / _LOCK
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o666)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size:
            raise FileExistsError(f"expected an empty lock file at {path}")
        yield fd
    finally:
        os.close(fd)
