"""The free sample gauge must preserve every unordered pair, including the diagonal."""

import numpy as np
import pytest

from haplotype_reconstruction.science.phase.release import _gauge_messages
from haplotype_reconstruction.science.phase.release_kernels import posterior_bins

pytestmark = pytest.mark.method_unit("fp18")


@pytest.mark.parametrize("k", [4, 30])
def test_ordered_anchor_preserves_unordered_marginals_both_directions(k):
    p = np.full((k, k), 1e-20)
    p[0, 0] = .0008
    p[0, 1] = p[1, 0] = .9986 / 2
    p[2, 3] = p[3, 2] = .0006 / 2
    labels = np.arange(k)
    a = b = np.log(p)[:, :, None] * .5
    f, r, keep = _gauge_messages(a, b, labels[:, None] < labels[None, :], labels, labels)
    for left, right in [(f, b), (a, np.where(keep[:, :, None], r, -np.inf))]:
        post = posterior_bins(left[None], right[None])[0]
        np.testing.assert_allclose(post + post.T, 2 * p, rtol=1e-9, atol=1e-10)
        assert .9985 < post[0, 1] < .999
