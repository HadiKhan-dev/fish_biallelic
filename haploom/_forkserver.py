"""Share already compiled inference objects from a managed forkserver.

The application still prepares and validates the required layouts
under its grant. Here only compatible, available cache hits can be
loaded. A missing or contested entry stays with its ordinary owner.
"""

from . import kernels, local, quality


def _share():
    directory = kernels._base() / kernels._identity()["key"]
    if directory.is_dir():
        tasks = (*local.kernel_tasks(), "read-emissions", "variants", *quality.kernel_tasks())
        names = kernels._select(tasks)
        for name, kernel in kernels._bind(directory, names).items():
            kernels._load(name, kernel, cached_only=True)


try:
    _share()
except OSError:
    # The forkserver can be starting a formatter with no native
    # dependencies. Only a worker needing the cache can require it.
    pass
