# Installation

The supported platform is **Linux x86_64 on CPUs**. A GPU is not required or used.
Use an isolated Python environment and the wheel or source archive supplied with
the release. Package metadata requires Python 3.14 or later. The tested reference uses Python
3.14.8; the [generated environment reference](../reference/environment.md) lists
the exact dependency set. Later combinations require validation.

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install ./dist/haplotype_reconstruction-4.55.0-py3-none-any.whl
haplotypes --help
```

To install the source distribution instead, select its release archive:

```sh
python -m pip install ./dist/haplotype_reconstruction-4.55.0.tar.gz
```

These commands install an existing release artifact; replace the filename with the
artifact you downloaded. The source distribution includes the documentation and
small validation fixtures. The wheel installs the Python package and the
`haplotypes` command. `python -m haplotype_reconstruction` exposes the same CLI.

The release's `requirements-tested.txt` and installed package metadata are the
machine-readable dependency records. The dependency envelope is tested as a set,
rather than treating arbitrary combinations as interchangeable. Numerical-library
versions form part of a run's numerical-policy identity.

The first computation may compile kernels. The cache is outside the installed
package; it does not require write access to `site-packages`. Compiled kernels are
kept per host and per code version (in memory or temporary storage, under
`[execution] scratch` when set, or under `NUMBA_CACHE_DIR`), so later runs and
concurrent steps on the same host reuse them. Opening a cache evicts idle keys as needed
toward a 2 GiB budget per host and cache root. An unavailable cache falls back to compilation.
Use the documented execution settings for CPU and scratch placement. Configure scientific
behaviour through TOML. See [runtime controls](../reference/environment.md).

Continue with the [quick start](quickstart.md). Configuration files use `version = 4`.
