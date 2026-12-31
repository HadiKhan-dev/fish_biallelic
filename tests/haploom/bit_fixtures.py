"""Convert explicit probabilities of small independent controls to the inference coordinates."""

from types import SimpleNamespace

import numpy as np
from scipy.special import logit


class ProbabilityRows(SimpleNamespace):
    @property
    def bit_log_odds(self):
        return logit(self.alt_probability)

    @property
    def orientation_log_odds(self):
        return logit(self.row_orientation)


def donor_logs(alt):
    with np.errstate(divide="ignore"):
        return np.log(np.stack((1.-alt, alt, 1.-alt, alt), axis=-1))
