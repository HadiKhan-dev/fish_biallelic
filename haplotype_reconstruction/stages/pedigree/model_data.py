"""Load the numerical coefficients and calibration curves bound into the pedigree derivation."""

from pathlib import Path

import numpy as np

DIRECTORY = Path(__file__).resolve().parents[2] / "science" / "pedigree" / "budget"


def pair_table(folder=DIRECTORY):
    with np.load(folder / "j_pair.npz") as fp:
        return float(fp["base"]), fp["trees"]


def forests(folder=DIRECTORY):
    with np.load(folder / "h_models.npz") as fp:
        return fp["intercept"], fp["nodes"]


def upstream(folder=DIRECTORY):
    return (*pair_table(folder), *forests(folder))


def models():
    additional = ()
    for name in ("edge.npz", "directional.npz", "sib.npz"):
        with np.load(DIRECTORY.joinpath(name)) as f:
            additional += (float(f["base"]), f["trees"] if name == "directional.npz" else f["nodes"])
    with np.load(DIRECTORY.joinpath("transmit.npz")) as f:
        return upstream(), float(f["intercept"][0]), f["nodes"], additional


def tables():
    return np.stack(
        [
            np.loadtxt(DIRECTORY.joinpath(k + ".csv"), delimiter=",", skiprows=1)
            for k in ("npair", "nnone", "nsingle", "partial", "other", "sibship", "combined", "set")
        ]
    )
