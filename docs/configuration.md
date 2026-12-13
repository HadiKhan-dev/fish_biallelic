# Configuration

See [running a cross](user/running.md), the generated [settings reference](reference/settings.md).

The [pedigree decision](methods/pedigree.md#pd18) uses the package's shared error
budget. The fitted coefficients and calibration curves ship with the package.
Their contents enter the pedigree checkpoint identity. No minimum genetic length
or resampling count selects which parent statements are available.

`[run] exclude_contigs` is a scientific input of final analysis, with an empty
default. It can change on resume because each included set has separate final
products. See [leaving contigs out](user/running.md#leaving-contigs-out-of-the-final-analysis).
