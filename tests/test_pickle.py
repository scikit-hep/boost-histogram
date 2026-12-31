from __future__ import annotations

import copy
import ctypes
import math
import sys
from pickle import dumps, loads

import numpy as np
import pytest
from pytest import approx

import boost_histogram as bh

ftype = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_double)


def python_convert(x):
    return ftype(x)


def pickle_roundtrip_protocol_2(x):
    return loads(dumps(x, 2))


def pickle_roundtrip_protocol_highest(x):
    return loads(dumps(x, -1))


@pytest.fixture(
    params=(
        pickle_roundtrip_protocol_2,
        pickle_roundtrip_protocol_highest,
        copy.copy,
        copy.deepcopy,
    )
)
def copy_fn(request):
    return request.param


@pytest.mark.parametrize(
    "opts", [{}, {"growth": True}, {"underflow": True, "overflow": True}]
)
def test_options(copy_fn, opts):
    orig = bh.axis.Traits(**opts)
    new = copy_fn(orig)
    assert new == orig


@pytest.mark.parametrize(
    ("accum", "args"),
    [
        (bh.accumulators.Sum, (12,)),
        (bh.accumulators.WeightedSum, (1.5, 2.5)),
        (bh.accumulators.Mean, (5, 1.5, 2.5)),
        (bh.accumulators.WeightedMean, (1.5, 2.5, 3.5, 4.5)),
    ],
)
def test_accumulators(accum, args, copy_fn):
    orig = accum(*args)
    new = copy_fn(orig)
    assert new == orig


axes_creations = [
    (bh.axis.Regular, (4, 2, 4), {"underflow": False, "overflow": False}),
    (bh.axis.Regular, (4, 2, 4), {}),
    (bh.axis.Regular, (4, 2, 4), {"growth": True}),
    (bh.axis.Regular, (4, 2, 4), {"transform": bh.axis.transform.log}),
    (bh.axis.Regular, (4, 2, 4), {"transform": bh.axis.transform.sqrt}),
    (bh.axis.Regular, (4, 2, 4), {"transform": bh.axis.transform.Pow(0.5)}),
    (bh.axis.Regular, (4, 2, 4), {"circular": True}),
    (bh.axis.Variable, ([1, 2, 3, 4],), {}),
    (bh.axis.Variable, ([1, 2, 3, 4],), {"circular": True}),
    (bh.axis.Integer, (1, 4), {}),
    (bh.axis.Integer, (1, 4), {"circular": True}),
    (bh.axis.IntCategory, ([1, 2, 3],), {}),
    (bh.axis.IntCategory, ([1, 2, 3],), {"growth": True}),
    (bh.axis.StrCategory, (["1", "2", "3"],), {}),
    (bh.axis.StrCategory, (["1", "2", "3"],), {"growth": True}),
]


@pytest.mark.parametrize(("axis", "args", "opts"), axes_creations)
def test_axes(axis, args, opts, copy_fn):
    orig = axis(*args, **opts)
    new = copy_fn(orig)
    assert new == orig
    assert new.centers == approx(orig.centers)


@pytest.mark.parametrize(("axis", "args", "opts"), axes_creations)
def test_metadata_str(axis, args, opts, copy_fn):
    orig = axis(*args, **opts)
    orig.metadata = "foo"
    new = copy_fn(orig)
    assert new.metadata == orig.metadata
    new.metadata = orig.metadata
    assert new == orig
    assert new.centers == approx(orig.centers)


# Special test: Deepcopy should change metadata id, copy should not
def test_compare_copy_axis(metadata):
    orig = bh.axis.Regular(4, 0, 2, metadata=metadata)
    new = copy.copy(orig)
    dnew = copy.deepcopy(orig)

    assert orig.metadata is new.metadata
    assert orig.metadata == dnew.metadata
    if metadata is not copy.copy(metadata):
        assert orig.metadata is not dnew.metadata


# Special test: Deepcopy should change metadata id, copy should not
def test_compare_copy_hist(metadata):
    orig = bh.Histogram(bh.axis.Regular(4, 0, 2, metadata=metadata))
    new = copy.copy(orig)
    dnew = copy.deepcopy(orig)

    assert orig.axes[0].metadata is new.axes[0].metadata
    assert orig.axes[0].metadata == dnew.axes[0].metadata
    if metadata is not copy.copy(metadata):
        assert orig.axes[0].metadata is not dnew.axes[0].metadata


@pytest.mark.parametrize(("axis", "args", "opts"), axes_creations)
def test_metadata_any(axis, args, opts, copy_fn):
    orig = axis(*args, **opts)
    orig.metadata = (1, 2, 3)
    new = copy_fn(orig)
    assert new.metadata == orig.metadata
    new.metadata = orig.metadata
    assert new == orig


@pytest.mark.benchmark(group="histogram-pickling")
@pytest.mark.parametrize(
    ("storage", "extra"),
    [
        (bh.storage.AtomicInt64, {}),
        (bh.storage.Int64, {}),
        (bh.storage.Unlimited, {}),
        (bh.storage.Unlimited, {"weight"}),
        (bh.storage.Double, {"weight"}),
        (bh.storage.Weight, {"weight"}),
        (bh.storage.Mean, {"sample"}),
        (bh.storage.WeightedMean, {"weight", "sample"}),
        (bh.storage.MultiCell, {"MultiCell"}),
    ],
)
def test_storage(benchmark, copy_fn, storage, extra):
    n = 1000
    init_list = []
    if extra == {"MultiCell"}:
        init_list.append(3)
    hist = bh.Histogram(bh.axis.Integer(0, n), storage=storage(*init_list))
    x = np.arange(2 * (n + 2)) % (n + 2) - 1
    if extra == {}:
        hist.fill(x)
    elif extra == {"weight"}:
        hist.fill(x, weight=np.arange(2 * n + 4) + 1)
    elif extra == {"sample"}:
        hist.fill(x, sample=np.arange(2 * n + 4) + 1)
    elif extra == {"MultiCell"}:
        hist.fill(x, weight=np.reshape(np.arange(3 * (2 * n + 4)) + 1, (2 * n + 4, 3)))
    else:
        hist.fill(x, weight=np.arange(2 * n + 4) + 1, sample=np.arange(2 * n + 4) + 1)

    new = benchmark(copy_fn, hist)
    assert np.asarray(hist.view(True)) == approx(np.asarray(new.view(True)))
    assert new == hist


def test_histogram_regular(copy_fn):
    hist = bh.Histogram(bh.axis.Regular(4, 1, 2), bh.axis.Regular(8, 3, 6))

    new = copy_fn(hist)
    assert hist == new


def test_histogram_fancy(copy_fn):
    hist = bh.Histogram(bh.axis.Regular(4, 1, 2), bh.axis.Integer(0, 6))

    new = copy_fn(hist)
    assert hist == new


def test_histogram_metadata(copy_fn, metadata):
    hist = bh.Histogram(bh.axis.Regular(4, 1, 2, metadata=metadata))
    new = copy_fn(hist)
    assert hist == new


@pytest.mark.skipif(
    sys.implementation.name == "pypy",
    reason="Not remotely supported on PyPY, hangs forever",
)
@pytest.mark.skipif(
    sys.implementation.name == "graalpy",
    reason="Not supported, throws exception",
)
@pytest.mark.parametrize("mod", [np, math])
def test_pickle_transforms(mod, copy_fn):
    ax1 = bh.axis.Regular(
        100,
        1,
        100,
        transform=bh.axis.transform.Function(mod.log, mod.exp, convert=python_convert),
    )
    ax2 = copy_fn(ax1)
    ax3 = bh.axis.Regular(100, 1, 100, transform=bh.axis.transform.log)

    assert ax1 == ax2
    assert ax1.centers == approx(ax2.centers)
    assert ax2.centers == approx(ax3.centers)


def test_hist_axes_reference(copy_fn):
    h = bh.Histogram(bh.axis.Regular(10, 0, 1, metadata=1))
    h.axes[0].metadata = 2

    h2 = copy_fn(h)

    assert h2._hist is not h._hist
    assert h2.axes[0] is not h.axes[0]

    assert h2.axes[0].metadata == 2

    h.axes[0].metadata = 3
    assert h2._axis(0).metadata == 2
    assert h2.axes[0].metadata == 2


def test_hist_axes_reference_arbitrary(copy_fn):
    h = bh.Histogram(bh.axis.Regular(10, 0, 1))
    h.other = 2

    h2 = copy_fn(h)

    assert h2._hist is not h._hist

    assert h2.other == 2

    h.other = 3
    assert h2.other == 2


def test_hist_reference_arbitrary(copy_fn):
    h = bh.Histogram(bh.axis.Regular(10, 0, 1))
    h.axes[0].other = 2

    h2 = copy_fn(h)

    assert h2._hist is not h._hist
    assert h2.axes[0] is not h.axes[0]

    assert h2.axes[0].other == 2

    h.axes[0].other = 3
    assert h2._axis(0).other == 2
    assert h2.axes[0].other == 2


def test_axis_wrapped(copy_fn):
    ax = bh.axis.Regular(10, 0, 2)
    ax2 = copy_fn(ax)

    assert ax._ax is not ax2._ax


def test_trans_wrapped(copy_fn):
    tr = bh.axis.transform.Pow(2)
    tr2 = copy_fn(tr)

    assert tr._this is not tr2._this


# Testing #342
# https://github.com/cloudpipe/cloudpickle/issues/592
@pytest.mark.skipif(
    sys.implementation.name == "pypy",
    reason="cloudpickle does not work with the latest PyPy",
)
def test_cloudpickle():
    cloudpickle = pytest.importorskip("cloudpickle")
    h = bh.Histogram(bh.axis.Regular(50, 0, 20))
    h.fill([1, 2, 3, 4, 5])
    h2 = loads(cloudpickle.dumps(h))

    assert h == h2
    assert h is not h2


@pytest.mark.parametrize("storage", [bh.storage.Double, bh.storage.Int64])
def test_pickle_fixed_buffer(storage):
    h = bh.Histogram(
        bh.axis.Variable([0, 1, 3], metadata="x"),
        bh.axis.Integer(0, 2),
        storage=storage(),
    )
    bins = h.view(flow=True)
    bins[...] = np.arange(bins.size).reshape(bins.shape)
    expected = bins.copy()

    buffers = []
    payload = dumps(h, protocol=5, buffer_callback=buffers.append)
    # Only the flat storage may borrow memory, not the axis edges.
    assert sum(np.shares_memory(b.raw(), bins) for b in buffers) == 1
    del bins, h

    # An out-of-band buffer must keep the C++ storage alive. Loading still
    # gives an independent histogram, including all flow bins.
    restored = loads(payload, buffers=buffers)
    np.testing.assert_array_equal(restored.view(flow=True), expected)
    assert restored.axes[0].metadata == "x"
    np.testing.assert_array_equal(restored.axes[0].edges, [0, 1, 3])
    assert all(not np.shares_memory(b.raw(), restored.view(flow=True)) for b in buffers)


def test_pickle_growth_buffer_snapshot():
    h = bh.Histogram(bh.axis.Integer(0, 2), bh.axis.StrCategory(["x"], growth=True))
    h.fill(0, "x")
    buffers = []
    payload = dumps(h, protocol=5, buffer_callback=buffers.append)
    assert all(not np.shares_memory(b.raw(), h.view(flow=True)) for b in buffers)
    h.fill(1, "y")
    restored = loads(payload, buffers=buffers)
    assert restored.shape == (2, 1)
    assert restored[0, 0] == 1


def test_pickle_legacy_buffer_snapshot():
    h = bh.Histogram(bh.axis.Integer(0, 2))
    h.fill(1)
    state = h._hist.__getstate__()
    legacy = h._hist.__reduce_ex__(4)[2]
    h.reset()
    for snapshot in (state, legacy):
        np.testing.assert_array_equal(snapshot[-1], [0, 0, 1, 0])


# Regression tests for gh-1143: a corrupted pickle state must raise instead
# of writing/reading out of bounds.
def _corrupt_state(h, corrupt):
    ch = h._hist
    state = list(ch.__getstate__())
    # the (last) flat numpy buffer in the state is the storage data
    (idx,) = [i for i, x in enumerate(state) if isinstance(x, np.ndarray)][-1:]
    state[idx] = corrupt(state[idx])
    new = ch.__class__.__new__(ch.__class__)
    new.__setstate__(tuple(state))


def test_corrupted_pickle_truncated_buffer():
    h = bh.Histogram(bh.axis.Regular(4, 0, 1), storage=bh.storage.Weight())
    h.fill([0.1, 0.2])

    with pytest.raises(RuntimeError, match="not a multiple of 2"):
        _corrupt_state(h, lambda a: a[:-1])


def test_corrupted_pickle_non_array():
    h = bh.Histogram(bh.axis.Regular(4, 0, 1), storage=bh.storage.Weight())
    h.fill([0.1, 0.2])

    with pytest.raises(ValueError, match="expected a numpy array"):
        _corrupt_state(h, lambda _: "not an array")


def test_corrupted_pickle_mean_storage():
    h = bh.Histogram(bh.axis.Regular(4, 0, 1), storage=bh.storage.Mean())
    h.fill([0.1, 0.2], sample=[1.0, 2.0])

    with pytest.raises(RuntimeError, match="not a multiple of 3"):
        _corrupt_state(h, lambda a: a[:-1])
