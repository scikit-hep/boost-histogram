from __future__ import annotations

import numpy as np
import pytest

import boost_histogram as bh


@pytest.mark.parametrize("storage", [bh.storage.Mean, bh.storage.WeightedMean])
@pytest.mark.parametrize("axis", [0, 1])
def test_rebin_groups_mean(storage: type, axis: int) -> None:
    h = bh.Histogram(
        bh.axis.Regular(4, 0, 4), bh.axis.Regular(4, 0, 4), storage=storage()
    )
    x = np.array([-1.0, 0.5, 0.5, 1.5, 2.5, 3.5, 3.5, 5.0])
    y = np.array([0.5, 0.5, 1.5, 1.5, 2.5, 3.5, 0.5, 3.5])
    sample = np.array([5.0, 10.0, 12.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    weight = np.array([1.0, 2.0, 1.0, 3.0, 1.0, 2.0, 4.0, 1.0])
    if storage is bh.storage.WeightedMean:
        h.fill(x, y, sample=sample, weight=weight)
    else:
        h.fill(x, y, sample=sample)

    expected = h[{axis: bh.rebin(2)}]
    actual = h[{axis: bh.rebin(groups=[2, 2])}]

    a = np.asarray(actual.view(flow=True))
    e = np.asarray(expected.view(flow=True))
    for field in a.dtype.names or ():
        np.testing.assert_allclose(a[field], e[field], equal_nan=True)


def test_rebin_groups_mean_1d() -> None:
    h = bh.Histogram(bh.axis.Regular(4, 0, 4), storage=bh.storage.Mean())
    h.fill([0.5, 1.5, 2.5, 3.5], sample=[10.0, 20.0, 30.0, 40.0])
    actual = h[:: bh.rebin(groups=[2, 2])]
    np.testing.assert_allclose(actual.values(), [15.0, 35.0])
    np.testing.assert_allclose(actual.view().variance, [50.0, 50.0])
