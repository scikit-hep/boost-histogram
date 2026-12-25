from __future__ import annotations

import copy
import json
import operator
import sys
import threading
import time
from pickle import dumps, loads

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import boost_histogram as bh
from boost_histogram import _core
from boost_histogram.serialization import from_uhi, remove_writer_info, to_uhi


def coo_dict(h):
    """Map of (multi-index) -> value for the filled cells, order-independent."""
    indices, values = h.to_coo()
    return {tuple(int(i[j]) for i in indices): v for j, v in enumerate(values)}


def pickle_roundtrip(x):
    return loads(dumps(x))


def test_construct_and_fill():
    h = bh.Histogram(bh.axis.Regular(1000, 0, 1000), storage=bh.storage.DoubleSparse())
    assert h.storage_type is bh.storage.DoubleSparse

    h.fill([1.5, 1.5, 5.5, 900.5])
    assert h.sum() == 4.0
    # Point reads go through C++ at(), not the (unavailable) dense view.
    assert h[1] == 2.0
    assert h[5] == 1.0
    assert h[900] == 1.0
    assert h[2] == 0.0


def test_stays_sparse_after_ops():
    h = bh.Histogram(bh.axis.Regular(100, 0, 100), storage=bh.storage.DoubleSparse())
    h.fill([1.5, 50.5, 50.5])

    # Slicing and projection use C++ algorithms and must keep sparse storage.
    sliced = h[10:60]
    assert sliced.storage_type is bh.storage.DoubleSparse
    assert sliced.sum() == 2.0

    h2 = bh.Histogram(
        bh.axis.Regular(5, 0, 5),
        bh.axis.Regular(5, 0, 5),
        storage=bh.storage.DoubleSparse(),
    )
    h2.fill([1.5, 1.5], [2.5, 2.5])
    projected = h2.project(0)
    assert projected.storage_type is bh.storage.DoubleSparse
    assert projected.sum() == 2.0


def test_to_coo_filled_cells_only():
    h = bh.Histogram(
        bh.axis.Regular(5, 0, 5),
        bh.axis.IntCategory([10, 20, 30]),
        storage=bh.storage.DoubleSparse(),
    )
    h.fill([1.5, 1.5, 3.5], [10, 10, 30])

    indices, values = h.to_coo()
    assert isinstance(indices, tuple)
    assert len(indices) == 2
    # One entry per distinct filled bin.
    assert len(values) == 2
    assert coo_dict(h) == {(1, 0): 2.0, (3, 2): 1.0}


def test_to_coo_flow():
    h = bh.Histogram(bh.axis.Regular(10, 0, 10), storage=bh.storage.DoubleSparse())
    h.fill([-5, 5.5, 100])  # underflow, normal bin 5, overflow

    # Without flow, the flow cells are dropped, indices run 0..size-1.
    assert coo_dict(h) == {(5,): 1.0}

    # With flow, underflow sits at index 0, overflow at extent-1 (== 11 here).
    indices_f, values_f = h.to_coo(flow=True)
    flow_map = {int(indices_f[0][j]): v for j, v in enumerate(values_f)}
    assert flow_map == {0: 1.0, 6: 1.0, 11: 1.0}


def test_view_and_asarray_raise_but_copies_densify():
    h = bh.Histogram(bh.axis.Regular(5, 0, 5), storage=bh.storage.DoubleSparse())
    h.fill([1.5])

    # The zero-copy buffer view (and implicit array conversion) are unsupported.
    with pytest.raises(TypeError, match="to_coo"):
        h.view()
    with pytest.raises(TypeError):
        np.asarray(h)

    # The explicit copying accessors densify and keep working.
    assert_array_equal(h.values(), [0, 1, 0, 0, 0])
    assert_array_equal(h.counts(), [0, 1, 0, 0, 0])
    assert_array_equal(h.variances(), [0, 1, 0, 0, 0])


def test_copy_accessors_match_dense():
    axes = (bh.axis.Regular(10, 0, 10), bh.axis.IntCategory([5, 6, 7]))
    x = np.array([-1, 0.5, 0.5, 3.5, 9.5, 100])
    y = np.array([5, 6, 6, 7, 5, 6])

    dense = bh.Histogram(*axes, storage=bh.storage.Double())
    dense.fill(x, y)
    sparse = bh.Histogram(*axes, storage=bh.storage.DoubleSparse())
    sparse.fill(x, y)

    for flow in (False, True):
        assert_array_equal(sparse.values(flow=flow), dense.values(flow=flow))
        assert_array_equal(sparse.counts(flow=flow), dense.counts(flow=flow))
        assert_array_equal(sparse.variances(flow=flow), dense.variances(flow=flow))


def test_to_coo_dense_simple():
    h = bh.Histogram(bh.axis.Regular(5, 0, 5), bh.axis.Integer(0, 3))
    h.fill([3.5, 1.5, 1.5, -1], [2, 0, 0, 1])

    (x, y), values = h.to_coo()
    assert_array_equal(x, [1, 3])
    assert_array_equal(y, [0, 2])
    assert_array_equal(values, [2.0, 1.0])

    # The values are a copy.
    values[:] = 7
    assert h[1, 0] == 2.0

    (x, y), values = h.to_coo(flow=True)
    assert_array_equal(x, [0, 2, 4])
    assert_array_equal(y, [2, 1, 3])
    assert_array_equal(values, [1.0, 2.0, 1.0])


@pytest.mark.parametrize(
    "storage", [bh.storage.Int64, bh.storage.AtomicInt64, bh.storage.Unlimited]
)
def test_to_coo_dense_other_storages(storage):
    h = bh.Histogram(bh.axis.Regular(5, 0, 5), storage=storage())
    h.fill([3.5, 1.5, 1.5])
    (x,), values = h.to_coo()
    assert_array_equal(x, [1, 3])
    assert_array_equal(values, [2, 1])
    assert values.dtype == h.view().dtype


def test_to_coo_dense_filled_is_any_field():
    h = bh.Histogram(bh.axis.Regular(4, 0, 4), storage=bh.storage.Weight())
    # Weights that cancel leave a variance, so the cell is not empty.
    h.fill([1.5, 1.5, 3.5], weight=[1, -1, np.nan])
    (x,), values = h.to_coo()
    assert_array_equal(x, [1, 3])
    assert_array_equal(values.value, [0, np.nan])
    assert_array_equal(values.variance, [2, np.nan])


@pytest.mark.parametrize("flow", [False, True])
def test_to_coo_multi_cell(flow):
    h = bh.Histogram(
        bh.axis.Regular(3, 0, 3),
        bh.axis.Regular(4, 0, 4),
        storage=bh.storage.MultiCell(2),
    )
    h.fill([0.5, 1.5, -1], [0.5, 3.5, 1], weight=np.array([[1, 2], [0, 3], [4, 5]]))
    indices, values = h.to_coo(flow=flow)
    assert len(indices) == 2
    # The entry index comes first, as in view().
    assert values.shape == (2, 3 if flow else 2)
    assert_array_equal(values, h.view(flow=flow)[(slice(None), *indices)])
    assert values.sum() == h.view(flow=flow).sum()


@pytest.mark.parametrize("filled", [False, True])
def test_to_coo_dense_rank_zero(filled):
    data = [1.5, 2.5] if filled else []

    h = bh.Histogram(bh.axis.Regular(5, 0, 5))
    h.fill(data)
    indices, values = h.project().to_coo()
    assert indices == ()
    assert_array_equal(values, [2.0] if filled else [])

    h = bh.Histogram(bh.axis.Regular(5, 0, 5), storage=bh.storage.Mean())
    h.fill(data, sample=data)
    indices, values = h.project().to_coo()
    assert indices == ()
    assert isinstance(values, bh.view.MeanView)
    assert_array_equal(values.value, [2.0] if filled else [])

    h = bh.Histogram(bh.axis.Regular(5, 0, 5), storage=bh.storage.MultiCell(3))
    h.fill(data, weight=np.ones((len(data), 3)))
    indices, values = h.project().to_coo()
    assert indices == ()
    assert_array_equal(values, np.full((3, int(filled)), 2.0))


def test_repr_and_str_do_not_densify():
    # A huge axis would be impossible to densify; repr/str must still work.
    h = bh.Histogram(bh.axis.Regular(10**9, 0, 1), storage=bh.storage.DoubleSparse())
    h.fill([0.5, 0.5])
    assert "DoubleSparse" in repr(h)
    assert "Sum: 2" in repr(h)
    # __str__ falls back to repr for sparse rather than rendering every bin.
    assert "DoubleSparse" in str(h)


@pytest.mark.skipif(sys.maxsize <= 2**32, reason="linear keys overflow on 32-bit")
def test_huge_axis_ops_iterate_filled_cells_only():
    # sum/empty/== (and repr, which calls sum) must iterate the filled cells,
    # not the logical grid -- a dense iteration over 10**15 cells would never
    # finish, defeating the entire point of sparse storage.
    axes = [bh.axis.Regular(100_000, 0, 1) for _ in range(3)]
    h = bh.Histogram(*axes, storage=bh.storage.DoubleSparse())
    assert h.empty()
    assert h.empty(flow=True)
    assert h.sum() == 0.0

    h.fill([0.5, 0.5, 2.0], [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])  # one overflow
    assert h.sum() == 2.0
    assert h.sum(flow=True) == 3.0
    assert not h.empty()
    assert h == h.copy()
    assert h != bh.Histogram(*axes, storage=bh.storage.DoubleSparse())

    # Add, slice, project, and integrate must also skip the dense grid; any
    # O(extent) walk over 10**15 cells would hang here.
    total = h + h.copy()
    assert total.sum(flow=True) == 6.0
    assert stored_cells(total) == 2

    sliced = h[40_000:60_000, :, :]
    assert sliced.sum(flow=True) == 3.0
    assert stored_cells(sliced) == 2

    projected = h.project(0)
    assert projected.sum(flow=True) == 3.0
    assert stored_cells(projected) == 2

    integrated = h[::sum, :, :]
    assert integrated.sum(flow=True) == 3.0


def test_sum_and_empty_match_dense():
    axes = (bh.axis.Regular(10, 0, 10), bh.axis.IntCategory([5, 6, 7]))
    x = [-1, 0.5, 0.5, 3.5, 9.5, 100]
    y = [5, 6, 6, 7, 5, 6]

    dense = bh.Histogram(*axes, storage=bh.storage.Double())
    dense.fill(x, y)
    sparse = bh.Histogram(*axes, storage=bh.storage.DoubleSparse())
    sparse.fill(x, y)

    for flow in (False, True):
        assert sparse.sum(flow=flow) == dense.sum(flow=flow)
        assert sparse.empty(flow=flow) == dense.empty(flow=flow)


def test_equality_ignores_explicit_zeros():
    # Subtracting histograms leaves explicit zeros in the hash map; equality,
    # sum, and empty must treat those the same as absent cells.
    h = bh.Histogram(bh.axis.Regular(5, 0, 5), storage=bh.storage.DoubleSparse())
    h.fill([1.5, 3.5])
    h -= h.copy()

    fresh = bh.Histogram(bh.axis.Regular(5, 0, 5), storage=bh.storage.DoubleSparse())
    assert h == fresh
    assert fresh == h
    assert h.empty(flow=True)
    assert h.sum(flow=True) == 0.0


@pytest.mark.parametrize("copy_fn", [copy.copy, copy.deepcopy, pickle_roundtrip])
def test_copy_pickle_roundtrip(copy_fn):
    h = bh.Histogram(
        bh.axis.Regular(20, 0, 20),
        bh.axis.IntCategory([1, 2, 3]),
        storage=bh.storage.DoubleSparse(),
    )
    h.fill([-1, 5.5, 5.5, 100], [1, 2, 2, 3])

    h2 = copy_fn(h)
    assert h2 == h
    assert h2.sum(flow=True) == h.sum(flow=True)
    assert coo_dict(h2) == coo_dict(h)


def test_uhi_roundtrip_with_data():
    h = bh.Histogram(
        bh.axis.Regular(10, 0, 10),
        bh.axis.Regular(8, 0, 8),
        storage=bh.storage.DoubleSparse(),
    )
    h.fill([-1, 2.5, 2.5, 100], [3, 4, 4, 200])

    data = to_uhi(h)
    assert data["storage"]["type"] == "double"
    assert "index" in data["storage"]
    assert data["writer_info"]["boost-histogram"]["storage_type"] == "DoubleSparse"

    h2 = from_uhi(data)
    assert h2.storage_type is bh.storage.DoubleSparse
    assert h2 == h
    assert h2.sum(flow=True) == h.sum(flow=True)


def test_uhi_roundtrip_through_json():
    h = bh.Histogram(
        bh.axis.Regular(10, 0, 10),
        bh.axis.Regular(6, 0, 6),
        storage=bh.storage.DoubleSparse(),
    )
    h.fill([2.5, 2.5, 8.5], [1.5, 1.5, 3.5])

    data = json.loads(json.dumps(to_uhi(h), default=lambda x: x.tolist()))
    h2 = from_uhi(data)
    assert h2 == h


def test_uhi_structure_only():
    h = bh.Histogram(bh.axis.Regular(5, 0, 5), storage=bh.storage.DoubleSparse())
    h.fill([1.5, 1.5])

    data = to_uhi(h, keep_storage=False)
    h2 = from_uhi(data)
    assert h2.storage_type is bh.storage.DoubleSparse
    assert h2.sum(flow=True) == 0.0


def test_uhi_roundtrip_empty():
    h = bh.Histogram(bh.axis.Regular(5, 0, 5), storage=bh.storage.DoubleSparse())
    h2 = from_uhi(to_uhi(h))
    assert h2 == h
    assert h2.sum() == 0.0


def test_setitem_raises_on_sparse():
    """Sparse storage does not support direct assignment (no dense buffer)."""
    h = bh.Histogram(bh.axis.Regular(5, 0, 5), storage=bh.storage.DoubleSparse())
    for index in (0, slice(None), ..., np.array([0, 1])):
        with pytest.raises(TypeError, match=r"item assignment; fill\(\)"):
            h[index] = 1.0


def test_sparse_histogram_addition():
    """Adding two sparse histograms stays sparse and combines counts correctly."""
    h1 = bh.Histogram(bh.axis.Regular(5, 0, 5), storage=bh.storage.DoubleSparse())
    h1.fill([1.5, 3.5])

    h2 = bh.Histogram(bh.axis.Regular(5, 0, 5), storage=bh.storage.DoubleSparse())
    h2.fill([1.5, 4.5])

    h_sum = h1 + h2
    assert h_sum.storage_type is bh.storage.DoubleSparse
    assert h_sum[1] == 2.0
    assert h_sum[3] == 1.0
    assert h_sum[4] == 1.0
    assert h_sum[2] == 0.0

    # densified view should match a dense histogram with the same fills
    dense = bh.Histogram(bh.axis.Regular(5, 0, 5), storage=bh.storage.Double())
    dense.fill([1.5, 1.5, 3.5, 4.5])
    assert_array_equal(h_sum.values(), dense.values())


@pytest.mark.parametrize("op", ["mul", "truediv"])
def test_scalar_mul_div_stays_sparse(op):
    """Scalar * and / scale filled cells in place and preserve sparsity."""
    fn = getattr(operator, op)
    sparse = bh.Histogram(bh.axis.Regular(5, 0, 5), storage=bh.storage.DoubleSparse())
    sparse.fill([-1, 1.5, 1.5, 3.5, 100])  # includes flow cells
    dense = bh.Histogram(bh.axis.Regular(5, 0, 5), storage=bh.storage.Double())
    dense.fill([-1, 1.5, 1.5, 3.5, 100])

    result = fn(sparse, 2.0)
    assert result.storage_type is bh.storage.DoubleSparse
    # Original is untouched (operator returns a copy).
    assert_array_equal(sparse.values(flow=True), dense.values(flow=True))
    for flow in (False, True):
        assert_array_equal(result.values(flow=flow), fn(dense, 2.0).values(flow=flow))


def test_scalar_imul_in_place_stays_sparse():
    h = bh.Histogram(bh.axis.Regular(5, 0, 5), storage=bh.storage.DoubleSparse())
    h.fill([1.5, 1.5, 3.5])
    h *= 3
    assert h.storage_type is bh.storage.DoubleSparse
    assert_array_equal(h.values(), [0, 6, 0, 3, 0])


@pytest.mark.parametrize("op", ["+", "-"])
def test_scalar_add_sub_refused(op):
    """Scalar +/- would fill every cell, so sparse storage refuses them."""
    fn = {"+": operator.add, "-": operator.sub}[op]
    h = bh.Histogram(bh.axis.Regular(5, 0, 5), storage=bh.storage.DoubleSparse())
    h.fill([1.5])
    with pytest.raises(TypeError, match="fill every cell"):
        fn(h, 2.0)


def test_scalar_divided_by_sparse_refused():
    h = bh.Histogram(bh.axis.Regular(5, 0, 5), storage=bh.storage.Int64Sparse())
    h.fill([1.5])
    with pytest.raises(TypeError, match="does not support division by a histogram"):
        2 / h


def _mixed_axes_hist():
    h = bh.Histogram(
        bh.axis.Regular(5, 0, 5),
        bh.axis.IntCategory([10, 20, 30]),
        storage=bh.storage.DoubleSparse(),
    )
    h.fill([1.5, 1.5, 3.5], [10, 10, 30])
    return h


@pytest.mark.parametrize(
    "storages",
    [
        (bh.storage.DoubleSparse, bh.storage.Double),
        (bh.storage.Int64Sparse, bh.storage.Int64),
        (bh.storage.WeightSparse, bh.storage.Weight),
        (bh.storage.MeanSparse, bh.storage.Mean),
        (bh.storage.WeightedMeanSparse, bh.storage.WeightedMean),
    ],
    ids=lambda s: s[0].__name__,
)
@pytest.mark.parametrize(
    "index",
    [
        (2, slice(None), slice(None)),
        (slice(None), bh.loc(20), slice(None)),
        (slice(None), slice(None), -1),
        (3, slice(None), 1),
        {0: 2},
        (bh.underflow, ...),
        (bh.overflow, ...),
        (slice(None), bh.overflow, slice(None)),
        (2, slice(None), slice(1, 3)),
        (slice(1, 5, bh.rebin(2)), 0, slice(1, 3)),
        (slice(None, None, sum), 1, slice(None)),
        (slice(0, 4, sum), 1, slice(None, None, sum)),
    ],
    ids=str,
)
def test_pick_with_slice_matches_dense(storages, index):
    rng = np.random.default_rng(42)
    n = 60
    args = (
        rng.uniform(-1, 6, n),
        rng.choice([10, 20, 30, 40], n),
        rng.integers(0, 4, n),
    )
    kwargs = {}
    if "Mean" in storages[0].__name__:
        kwargs["sample"] = rng.normal(size=n)

    def make(storage):
        h = bh.Histogram(
            bh.axis.Regular(5, 0, 5, metadata="x"),
            bh.axis.IntCategory([10, 20, 30]),
            bh.axis.Integer(0, 4, underflow=False, overflow=False, metadata="z"),
            storage=storage(),
        )
        return h.fill(*args, **kwargs)

    sparse, dense = (make(s)[index] for s in storages)
    if not isinstance(dense, bh.Histogram):
        # The cells are summed in a different order; repr hides the rounding.
        assert repr(sparse) == repr(dense)
        return
    assert sparse.storage_type is storages[0]
    assert sparse.axes == dense.axes
    got, expected = sparse._densify(flow=True), dense.view(flow=True)
    if expected.dtype.names:
        for name in expected.dtype.names:
            np.testing.assert_allclose(got[name], expected[name], atol=1e-12)
    else:
        assert_array_equal(got, expected)


def test_pick_missing_flow_bin_raises():
    h = bh.Histogram(
        bh.axis.Regular(5, 0, 5, underflow=False, overflow=False),
        bh.axis.Regular(5, 0, 5),
        storage=bh.storage.DoubleSparse(),
    )
    for flow_bin in (bh.underflow, bh.overflow):
        with pytest.raises(IndexError, match="flow bin"):
            _ = h[flow_bin, :]


def test_pick_with_slice_keeps_map_sparse():
    sparse, dense = _wide_pair()
    picked = sparse[:, bh.loc(int(sparse.to_coo()[0][1][0])), :]
    assert 0 < stored_cells(picked) < stored_cells(sparse)

    # The picked cells come from a copy, so the original does not change.
    picked *= 2
    assert_array_equal(sparse.values(flow=True), dense.values(flow=True))


def test_list_pick_indexing_raises():
    """Categorical list selection needs a dense view."""
    h = _mixed_axes_hist()
    with pytest.raises(TypeError, match="list index"):
        _ = h[:, [0, 2]]


def test_group_rebin_raises():
    h = _mixed_axes_hist()
    with pytest.raises(TypeError, match="rebin with groups"):
        _ = h[:: bh.rebin(groups=[1, 4]), :]


def test_vectorized_array_indexing_raises():
    h = bh.Histogram(bh.axis.Regular(5, 0, 5), storage=bh.storage.DoubleSparse())
    h.fill([1.5, 3.5])
    with pytest.raises(TypeError, match="NumPy array index"):
        _ = h[np.array([0, 1, 2])]


@pytest.mark.parametrize(
    "make_index",
    [
        pytest.param(lambda: slice(1, 4), id="slice"),
        pytest.param(lambda: slice(None, None, bh.rebin(2)), id="rebin"),
        pytest.param(lambda: slice(None, None, sum), id="sum"),
    ],
)
def test_reduce_indexing_stays_sparse(make_index):
    """Slicing, rebin, and integration delegate to C++ and stay sparse."""
    h = bh.Histogram(bh.axis.Regular(10, 0, 10), storage=bh.storage.DoubleSparse())
    h.fill([1.5, 5.5, 5.5, 8.5])
    result = h[make_index()]
    if isinstance(result, bh.Histogram):
        assert result.storage_type is bh.storage.DoubleSparse


def stored_cells(h):
    """Entries physically present in the hash map (explicit zeros included)."""
    return len(h.to_coo(flow=True)[1])


# ~1M logical cells with flow: a densified result or dense-grid walk shows up
# immediately as a huge stored-cell count.
def _wide_axes():
    return (
        bh.axis.Regular(100, 0, 100),
        bh.axis.IntCategory(range(100)),
        bh.axis.IntCategory(range(100)),
    )


def _wide_pair(n=50, seed=0):
    """The same random fills in a (sparse, dense) histogram pair."""
    rng = np.random.default_rng(seed)
    args = (
        rng.uniform(-1, 101, n),  # includes flow hits on axis 0
        rng.integers(0, 100, n),
        rng.integers(0, 100, n),
    )
    sparse = bh.Histogram(*_wide_axes(), storage=bh.storage.DoubleSparse())
    dense = bh.Histogram(*_wide_axes(), storage=bh.storage.Double())
    sparse.fill(*args)
    dense.fill(*args)
    return sparse, dense


def test_add_keeps_map_sparse():
    s1, d1 = _wide_pair(seed=1)
    s2, d2 = _wide_pair(seed=2)

    s = s1 + s2
    d = d1 + d2
    assert s.storage_type is bh.storage.DoubleSparse
    assert stored_cells(s) <= 100
    assert_array_equal(s.values(flow=True), d.values(flow=True))


def test_subtract_keeps_map_sparse():
    s1, d1 = _wide_pair(seed=1)
    s2, d2 = _wide_pair(seed=2)

    s = s1 - s2
    d = d1 - d2
    assert stored_cells(s) <= 100
    assert_array_equal(s.values(flow=True), d.values(flow=True))

    # Exact cancellation can leave explicit zeros, but only in filled cells.
    cancelled = s1 - s1.copy()
    assert stored_cells(cancelled) <= stored_cells(s1)
    assert cancelled.empty(flow=True)
    assert cancelled == bh.Histogram(*_wide_axes(), storage=bh.storage.DoubleSparse())


def test_add_merges_growable_category_axes():
    def new(storage):
        return bh.Histogram(
            bh.axis.Regular(4, 0, 4),
            bh.axis.StrCategory([], growth=True),
            storage=storage,
        )

    fills1 = ([0.5, 1.5, 1.5], ["a", "b", "b"])
    fills2 = ([1.5, 2.5], ["b", "c"])

    s1, s2 = new(bh.storage.DoubleSparse()), new(bh.storage.DoubleSparse())
    d1, d2 = new(bh.storage.Double()), new(bh.storage.Double())
    s1.fill(*fills1), d1.fill(*fills1)
    s2.fill(*fills2), d2.fill(*fills2)

    s = s1 + s2
    d = d1 + d2
    assert list(s.axes[1]) == list(d.axes[1])
    assert_array_equal(s.values(flow=True), d.values(flow=True))
    assert stored_cells(s) <= 5


@pytest.mark.parametrize("op", ["imul", "itruediv"])
def test_hist_mul_div_refused_for_sparse(op):
    """Cell-wise * and / between histograms would walk (and for /, fill with
    NaN) every logical cell, so sparse storage refuses them."""
    s1, _ = _wide_pair(seed=1)
    s2, _ = _wide_pair(seed=2)
    with pytest.raises(TypeError, match="does not support"):
        getattr(operator, op)(s1, s2)


@pytest.mark.parametrize(
    ("index_fn", "max_stored"),
    [
        pytest.param(lambda h: h[10:60, :, :], 50, id="slice"),
        pytest.param(lambda h: h[:: bh.rebin(2), :, :], 50, id="rebin"),
        pytest.param(lambda h: h[10 : 60 : bh.rebin(3), :, :], 50, id="slice-rebin"),
        pytest.param(lambda h: h[10:60:sum, :, :], 50, id="integrate"),
        pytest.param(lambda h: h.project(0), 50, id="project-1d"),
        pytest.param(lambda h: h.project(0, 2), 50, id="project-2d"),
    ],
)
def test_reduce_project_keep_map_sparse(index_fn, max_stored):
    s, d = _wide_pair()
    rs, rd = index_fn(s), index_fn(d)
    assert rs.storage_type is bh.storage.DoubleSparse
    assert stored_cells(rs) <= max_stored
    assert_array_equal(rs.values(flow=True), rd.values(flow=True))


def test_crop_reduce_matches_dense():
    s, d = _wide_pair()
    cmd = _core.algorithm.slice_and_rebin(0, 10, 60, 2, _core.algorithm.slice_mode.crop)
    rs = bh.Histogram(s._hist.reduce(cmd))
    rd = bh.Histogram(d._hist.reduce(cmd))
    assert stored_cells(rs) <= 50
    assert_array_equal(rs.values(flow=True), rd.values(flow=True))


def test_matches_dense_values():
    # The filled cells should agree with what a dense Double histogram records.
    axes = (bh.axis.Regular(10, 0, 10), bh.axis.IntCategory([5, 6, 7]))
    x = np.array([0.5, 0.5, 3.5, 9.5])
    y = np.array([5, 6, 6, 7])

    dense = bh.Histogram(*axes, storage=bh.storage.Double())
    dense.fill(x, y)
    sparse = bh.Histogram(*axes, storage=bh.storage.DoubleSparse())
    sparse.fill(x, y)

    dense_view = dense.view()
    rebuilt = np.zeros_like(dense_view)
    indices, values = sparse.to_coo()
    rebuilt[indices] = values
    assert_array_equal(rebuilt, dense_view)


# (sparse storage, dense equivalent, fill takes weight, fill takes sample)
SPARSE_STORAGES = [
    pytest.param(bh.storage.DoubleSparse, bh.storage.Double, True, False, id="double"),
    pytest.param(bh.storage.Int64Sparse, bh.storage.Int64, False, False, id="int64"),
    pytest.param(bh.storage.WeightSparse, bh.storage.Weight, True, False, id="weight"),
    pytest.param(bh.storage.MeanSparse, bh.storage.Mean, False, True, id="mean"),
    pytest.param(
        bh.storage.WeightedMeanSparse,
        bh.storage.WeightedMean,
        True,
        True,
        id="weighted_mean",
    ),
]
all_sparse = pytest.mark.parametrize(
    ("sparse_storage", "dense_storage", "w", "s"), SPARSE_STORAGES
)


def _storage_pair(sparse_storage, dense_storage, weight, sample, n=60, seed=3):
    """The same random fills in a (sparse, dense) histogram pair."""
    rng = np.random.default_rng(seed)
    args = (rng.uniform(-1, 6, n), rng.integers(-1, 4, n))  # includes flow hits
    kwargs = {}
    if weight:
        kwargs["weight"] = rng.uniform(0.5, 2, n)
    if sample:
        kwargs["sample"] = rng.normal(size=n)
    axes = (bh.axis.Regular(5, 0, 5), bh.axis.Regular(3, 0, 3))
    sparse = bh.Histogram(*axes, storage=sparse_storage()).fill(*args, **kwargs)
    dense = bh.Histogram(*axes, storage=dense_storage()).fill(*args, **kwargs)
    return sparse, dense


def _assert_matches_dense(sparse, dense):
    # The hash map order changes the summation order, so allow rounding.
    for flow in (False, True):
        for accessor in ("values", "variances", "counts"):
            got = getattr(sparse, accessor)(flow=flow)
            expected = getattr(dense, accessor)(flow=flow)
            if expected is None:
                assert got is None
            else:
                assert got.dtype == expected.dtype
                np.testing.assert_allclose(got, expected, rtol=1e-12)


@all_sparse
def test_all_sparse_fill_matches_dense(sparse_storage, dense_storage, w, s):
    sparse, dense = _storage_pair(sparse_storage, dense_storage, w, s)
    assert sparse.storage_type is sparse_storage
    assert sparse.kind == dense.kind
    assert repr(sparse.storage_type()) == f"{sparse_storage.__name__}()"
    _assert_matches_dense(sparse, dense)
    # Exact: a single cell does not depend on the map order.
    assert sparse[1, 1] == dense[1, 1]
    assert sparse[bh.underflow, bh.overflow] == dense[bh.underflow, bh.overflow]
    assert not sparse.empty()
    with pytest.raises(TypeError, match="sparse"):
        sparse.view()


@all_sparse
def test_all_sparse_sum(sparse_storage, dense_storage, w, s):
    sparse, dense = _storage_pair(sparse_storage, dense_storage, w, s)
    for flow in (False, True):
        got, expected = sparse.sum(flow=flow), dense.sum(flow=flow)
        if isinstance(expected, float):
            assert got == pytest.approx(expected)
        else:
            assert type(got) is type(expected)
            assert got.value == pytest.approx(expected.value)
            assert got.variance == pytest.approx(expected.variance)


@all_sparse
def test_all_sparse_to_coo(sparse_storage, dense_storage, w, s):
    sparse, dense = _storage_pair(sparse_storage, dense_storage, w, s)
    indices, values = sparse.to_coo(flow=True)
    dense_view = dense.view(flow=True)
    assert type(values) is type(dense_view)
    assert values.dtype == dense_view.dtype
    assert len(values) < dense_view.size
    assert_array_equal(values, dense_view[indices])


@all_sparse
@pytest.mark.parametrize("flow", [False, True])
@pytest.mark.parametrize("sort", [False, True])
def test_dense_to_coo_matches_sparse(sparse_storage, dense_storage, w, s, flow, sort):
    sparse, dense = _storage_pair(sparse_storage, dense_storage, w, s)
    sparse_indices, sparse_values = sparse.to_coo(flow=flow, sort=True)
    indices, values = dense.to_coo(flow=flow, sort=sort)
    assert type(values) is type(sparse_values)
    for got, want in zip(indices, sparse_indices, strict=True):
        assert got.dtype == want.dtype
        assert_array_equal(got, want)
    assert_array_equal(values, sparse_values)


@all_sparse
@pytest.mark.parametrize("copy_fn", [copy.copy, copy.deepcopy, pickle_roundtrip])
def test_all_sparse_copy_pickle(sparse_storage, dense_storage, w, s, copy_fn):
    sparse, _ = _storage_pair(sparse_storage, dense_storage, w, s)
    result = copy_fn(sparse)
    assert result.storage_type is sparse_storage
    assert result == sparse
    assert pickle_roundtrip(sparse_storage()) == sparse_storage()


@all_sparse
@pytest.mark.parametrize("through_json", [False, True])
def test_all_sparse_uhi_roundtrip(sparse_storage, dense_storage, w, s, through_json):
    sparse, dense = _storage_pair(sparse_storage, dense_storage, w, s)
    data = to_uhi(sparse)
    assert "index" in data["storage"]
    assert data["storage"]["type"] == to_uhi(dense)["storage"]["type"]
    info = data["writer_info"]["boost-histogram"]
    assert info["storage_type"] == sparse_storage.__name__
    if through_json:
        data = json.loads(
            json.dumps(data, default=lambda x: x.tolist()),
        )
    result = from_uhi(data)
    assert result.storage_type is sparse_storage
    # Mean storages rebuild the sum of deltas from the variance, so allow rounding.
    _assert_matches_dense(result, from_uhi(to_uhi(dense)))

    empty = from_uhi(to_uhi(bh.Histogram(*sparse.axes, storage=sparse_storage())))
    assert empty.storage_type is sparse_storage
    assert empty.empty(flow=True)


@all_sparse
def test_all_sparse_add_reduce_project(sparse_storage, dense_storage, w, s):
    sparse, dense = _storage_pair(sparse_storage, dense_storage, w, s)
    other_sparse, other_dense = _storage_pair(
        sparse_storage, dense_storage, w, s, seed=4
    )
    for got, expected in (
        (sparse + other_sparse, dense + other_dense),
        (sparse[1:4, :: bh.rebin(3)], dense[1:4, :: bh.rebin(3)]),
        (sparse[:, sum], dense[:, sum]),
        (sparse.project(1), dense.project(1)),
    ):
        assert got.storage_type is sparse_storage
        _assert_matches_dense(got, expected)


@all_sparse
@pytest.mark.parametrize("op", [operator.mul, operator.truediv])
def test_all_sparse_scalar_scale(sparse_storage, dense_storage, w, s, op):
    sparse, dense = _storage_pair(sparse_storage, dense_storage, w, s)
    expected = op(dense, 2.0)
    got = op(sparse, 2.0)
    # Like Int64 -> Double, an integer sparse storage is promoted.
    if sparse_storage is bh.storage.Int64Sparse:
        assert got.storage_type is bh.storage.DoubleSparse
    else:
        assert got.storage_type is sparse_storage
    assert_array_equal(got.values(flow=True), expected.values(flow=True))
    variances = expected.view(flow=True)
    if variances.dtype.names:
        indices, values = got.to_coo(flow=True)
        assert_array_equal(values, variances[indices])


def test_int64_sparse_stays_integer():
    h = bh.Histogram(bh.axis.Regular(5, 0, 5), storage=bh.storage.Int64Sparse())
    h.fill([1.5, 1.5, 3.5])
    assert isinstance(h[1], int)
    assert h.values().dtype == np.int64
    h *= 3
    assert h.storage_type is bh.storage.Int64Sparse
    assert h[1] == 6


def test_mean_sparse_requires_sample():
    h = bh.Histogram(bh.axis.Regular(5, 0, 5), storage=bh.storage.MeanSparse())
    with pytest.raises((TypeError, KeyError), match="sample"):
        h.fill([1.5])
    h.fill([1.5, 1.5], sample=[1, 3])
    assert h[1] == bh.accumulators.Mean(count=2, value=2, variance=2)


@pytest.mark.skipif(sys.platform.startswith("emscripten"), reason="needs threads")
def test_weight_sparse_threaded_fill():
    rng = np.random.default_rng(5)
    x = rng.uniform(0, 5, 10_000)
    weight = rng.uniform(size=10_000)
    axis = bh.axis.Regular(5, 0, 5)
    h = bh.Histogram(axis, storage=bh.storage.WeightSparse())
    h.fill(x, weight=weight, threads=4)
    ref = bh.Histogram(axis, storage=bh.storage.Weight()).fill(x, weight=weight)
    np.testing.assert_allclose(h.values(), ref.values())
    np.testing.assert_allclose(h.variances(), ref.variances())


@pytest.mark.skipif(sys.platform.startswith("emscripten"), reason="needs threads")
@all_sparse
def test_threaded_coo_and_pickle(sparse_storage, dense_storage, w, s):
    # to_coo, from_coo (scalar scale, UHI) and pickle release the GIL; run
    # them from several threads on one histogram that carries metadata.
    base, _ = _storage_pair(sparse_storage, dense_storage, w, s, n=5000)
    base.axes[0].metadata = {"a": 1}
    expected = coo_dict(base)
    errors = []

    def work():
        try:
            assert coo_dict(base) == expected
            assert pickle_roundtrip(base) == base
            assert from_uhi(to_uhi(base)).storage_type is sparse_storage
            assert coo_dict(base * 1.0) == expected
        except Exception as err:  # noqa: BLE001
            errors.append(err)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors


def _no_edges(monkeypatch):
    def edges(_self):
        raise AssertionError("edges array was built")

    monkeypatch.setattr(bh.axis.Axis, "edges", property(edges))


def test_grid_too_large_for_keys_raises():
    axes = [
        bh.axis.Regular(1000, 0, 1, underflow=False, overflow=False) for _ in range(7)
    ]
    with pytest.raises(OverflowError):
        bh.Histogram(*axes, storage=bh.storage.DoubleSparse())


@pytest.mark.skipif(sys.maxsize <= 2**32, reason="grid needs 64-bit keys")
def test_growth_past_key_range_raises():
    h = bh.Histogram(
        bh.axis.Regular(2**30, 0, 1, underflow=False, overflow=False),
        bh.axis.Regular(2**30, 0, 1, underflow=False, overflow=False),
        bh.axis.IntCategory([], growth=True),
        storage=bh.storage.DoubleSparse(),
    )
    # Boost keeps linear indices in intptr_t, so the grid must stay below 2**63.
    h.fill([0.5] * 7, [0.5] * 7, np.arange(7))
    assert h.sum() == 7
    with pytest.raises(OverflowError):
        h.fill(0.5, 0.5, 7)
    with pytest.raises(OverflowError):
        h.fill(0.5, 0.5, 0)


@pytest.mark.skipif(sys.maxsize <= 2**32, reason="grid needs 64-bit keys")
def test_grid_past_signed_index_range_raises():
    axes = [
        bh.axis.Regular(2**30, 0, 1, underflow=False, overflow=False),
        bh.axis.Regular(2**30, 0, 1, underflow=False, overflow=False),
        bh.axis.Regular(9, 0, 1, underflow=False, overflow=False),
    ]
    with pytest.raises(OverflowError):
        bh.Histogram(*axes, storage=bh.storage.DoubleSparse())


@pytest.mark.skipif(sys.maxsize <= 2**32, reason="grid needs 64-bit keys")
def test_project_past_signed_index_range_raises():
    # The empty category axis makes the source grid zero cells.
    h = bh.Histogram(
        bh.axis.StrCategory([], growth=True),
        bh.axis.Regular(2**30, 0, 1, underflow=False, overflow=False),
        bh.axis.Regular(2**30, 0, 1, underflow=False, overflow=False),
        bh.axis.Regular(9, 0, 1, underflow=False, overflow=False),
        storage=bh.storage.DoubleSparse(),
    )
    with pytest.raises(OverflowError):
        h.project(1, 2, 3)


@pytest.mark.skipif(sys.maxsize <= 2**32, reason="grid needs 64-bit keys")
def test_growth_remaps_filled_cells_only():
    h = bh.Histogram(
        bh.axis.Regular(10**6, 0, 1),
        bh.axis.Regular(10**6, 0, 1),
        bh.axis.StrCategory([], growth=True),
        storage=bh.storage.DoubleSparse(),
    )
    h.fill(0.5, 0.5, "a")
    h.fill(0.25, 0.75, "b")
    h.fill([-1, 2], [0.5, 0.5], ["c", "a"])

    indices, values = h.to_coo(flow=True)
    got = {tuple(int(i[j]) for i in indices): float(v) for j, v in enumerate(values)}
    assert got == {
        (500001, 500001, 0): 1.0,
        (250001, 750001, 1): 1.0,
        (0, 500001, 2): 1.0,
        (1000001, 500001, 0): 1.0,
    }


@all_sparse
def test_growth_matches_dense(sparse_storage, dense_storage, w, s):
    rng = np.random.default_rng(7)
    hists = [
        bh.Histogram(
            bh.axis.Regular(4, 0, 4, growth=True),
            bh.axis.Regular(3, 0, 3),
            bh.axis.Integer(0, 2, growth=True),
            bh.axis.IntCategory([], growth=True),
            storage=storage(),
        )
        for storage in (sparse_storage, dense_storage)
    ]
    for scale in (1, 3, 6):
        n = 40
        x = rng.uniform(-scale, 4 + scale, n)
        y = rng.uniform(-1, 4, n)
        i = rng.integers(-scale, 2 + scale, n)
        c = rng.integers(0, 2 * scale, n)
        kwargs = {}
        if w:
            kwargs["weight"] = rng.uniform(0.5, 2, n)
        if s:
            kwargs["sample"] = rng.normal(size=n)
        for h in hists:
            h.fill(x, y, i, c, **kwargs)
            h.fill(x[0] - 1, y[0], int(i[0]) + 1, 99 + scale, **kwargs_scalar(kwargs))
        sparse, dense = hists
        assert sparse.axes == dense.axes
        _assert_matches_dense(sparse, dense)


def kwargs_scalar(kwargs):
    return {k: v[0] for k, v in kwargs.items()}


def test_sum_is_compensated_like_dense():
    h = bh.Histogram(bh.axis.Regular(3, 0, 3), storage=bh.storage.DoubleSparse())
    h.fill([0.5, 1.5, 2.5], weight=[1e16, 1, -1e16])
    assert h.sum() == 1.0


def test_int64_sum_does_not_wrap():
    h = bh.Histogram(bh.axis.Regular(2, 0, 2), storage=bh.storage.Int64Sparse())
    h.fill([0.5, 1.5])
    h *= 2**62
    assert h.sum() == 2.0**63
    assert isinstance(h.sum(), float)


def test_scalar_mul_keeps_dense_refcount():
    h = bh.Histogram(bh.axis.Regular(3, 0, 1))
    before = sys.getrefcount(h._hist)
    for _ in range(100):
        h *= 1.0
    assert sys.getrefcount(h._hist) - before < 10


def test_indexing_keeps_refcount():
    h = bh.Histogram(bh.axis.Regular(3, 0, 1))
    index = np.array([0, 1])
    before = sys.getrefcount(h._hist)
    for _ in range(100):
        h[index] = h[index]
        h[1] = h[1]
        h[0:2] = h[0:2].view()
        h[bh.underflow] = h[bh.underflow]
    assert sys.getrefcount(h._hist) - before < 10


@pytest.mark.parametrize(
    "op",
    [
        lambda h: h / 0,
        lambda h: h * np.inf,
        lambda h: h * np.nan,
        lambda h: h.__itruediv__(0),
    ],
)
@all_sparse
def test_scalar_that_fills_empty_cells_refused(sparse_storage, dense_storage, w, s, op):
    sparse, _ = _storage_pair(sparse_storage, dense_storage, w, s)
    expected = sparse.copy()
    with pytest.raises(ValueError, match="empty"):
        op(sparse)
    assert sparse.storage_type is sparse_storage
    assert sparse == expected


def test_failed_division_keeps_integer_storage():
    h = bh.Histogram(bh.axis.Regular(3, 0, 3), storage=bh.storage.Int64Sparse())
    h.fill([0.5, 1.5])
    with pytest.raises(TypeError):
        h /= h
    assert h.storage_type is bh.storage.Int64Sparse
    assert h.axes[0] == bh.axis.Regular(3, 0, 3)


@all_sparse
def test_rank_zero_projection(sparse_storage, dense_storage, w, s):
    sparse, dense = _storage_pair(sparse_storage, dense_storage, w, s)
    for flow in (False, True):
        for name in ("values", "counts", "variances"):
            got = getattr(sparse.project(), name)(flow=flow)
            expected = getattr(dense.project(), name)(flow=flow)
            if expected is None:
                assert got is None
                continue
            assert got.shape == ()
            assert got == pytest.approx(expected)
    empty = bh.Histogram(storage=sparse_storage())
    assert empty.values() == 0


@pytest.mark.parametrize("storage", [bh.storage.DoubleSparse, bh.storage.Int64Sparse])
def test_unknown_variances_do_not_densify(storage, monkeypatch):
    h = bh.Histogram(bh.axis.Regular(5, 0, 5), storage=storage())
    h.fill([1.5], weight=[2])

    def densify(_self, _flow=False):
        raise AssertionError("densified")

    monkeypatch.setattr(bh.Histogram, "_densify", densify)
    assert h.variances() is None
    assert h.variances(flow=True) is None


@pytest.mark.skipif(sys.maxsize <= 2**32, reason="grid needs 64-bit keys")
def test_to_uhi_does_not_build_edges(monkeypatch):
    h = bh.Histogram(
        bh.axis.Regular(10**9, -1, 1),
        bh.axis.Integer(-5, 10**9),
        storage=bh.storage.DoubleSparse(),
    )
    h.fill(0.5, 3)
    _no_edges(monkeypatch)
    for keep_storage in (True, False):
        axes = to_uhi(h, keep_storage=keep_storage)["axes"]
        assert (axes[0]["lower"], axes[0]["upper"], axes[0]["bins"]) == (-1, 1, 10**9)
        assert (axes[1]["lower"], axes[1]["upper"]) == (-5, 10**9)
        assert isinstance(axes[0]["lower"], float)
        assert isinstance(axes[1]["lower"], int)


def test_integer_repr_does_not_build_edges(monkeypatch):
    h = bh.Histogram(bh.axis.Integer(-5, 10**9), storage=bh.storage.DoubleSparse())
    h.fill(3)
    _no_edges(monkeypatch)
    assert "Integer(-5, 1e+09)" in repr(h)
    assert "Integer(-5, 1e+09)" in str(h)


@pytest.mark.parametrize("flow", [True, False])
def test_from_coo_rejects_out_of_range_coordinates(flow):
    h = bh.Histogram(bh.axis.Regular(5, 0, 5), storage=bh.storage.DoubleSparse())
    limit = 7 if flow else 5
    bad = [-1, limit]
    if sys.maxsize > 2**32:
        bad.append(2**32 + 1)
    for coord in bad:
        with pytest.raises(IndexError):
            h._hist._from_coo(np.array([[1, coord]]), np.array([1.0, 1.0]), flow)
        assert h.empty(flow=True)
    h._hist._from_coo(np.array([[limit - 1]]), np.array([1.0]), flow)
    assert h.sum(flow=True) == 1


def test_pickle_rejects_keys_outside_grid():
    h = bh.Histogram(bh.axis.Regular(5, 0, 5), storage=bh.storage.DoubleSparse())
    h.fill([1.5, 2.5])
    state = list(h._hist.__getstate__())
    assert state[-3] == 7
    state[-2] = np.array([3, 7], dtype=np.uint64)
    cpp = type(h._hist).__new__(type(h._hist))
    with pytest.raises(RuntimeError, match="outside"):
        cpp.__setstate__(tuple(state))


def test_uhi_sparse_uses_standard_index_field():
    uhi_io = pytest.importorskip("uhi.io")
    h = bh.Histogram(
        bh.axis.Regular(4, 0, 4),
        bh.axis.IntCategory([1, 2]),
        storage=bh.storage.DoubleSparse(),
    )
    h.fill([-1, 1.5, 1.5, 9], [1, 2, 2, 7])
    data = to_uhi(h)
    assert "sparse" not in data["storage"]
    assert "indices" not in data["storage"]
    assert data["storage"]["index"].shape == (2, 3)

    dense = bh.Histogram(*h.axes, storage=bh.storage.Double())
    dense.fill([-1, 1.5, 1.5, 9], [1, 2, 2, 7])
    assert_array_equal(
        uhi_io.from_sparse(data)["storage"]["values"], dense.view(flow=True)
    )


@all_sparse
def test_uhi_sparse_without_writer_info(sparse_storage, dense_storage, w, s):
    sparse, dense = _storage_pair(sparse_storage, dense_storage, w, s)
    result = from_uhi(remove_writer_info(to_uhi(sparse), library=None))
    assert result.storage_type is sparse_storage
    _assert_matches_dense(result, from_uhi(to_uhi(dense)))


@pytest.mark.parametrize("values", [[1.0, 2.0, 3.0], [1.0, 2.0, 0.0]])
def test_uhi_sparse_duplicate_index_raises(values):
    h = bh.Histogram(
        bh.axis.Regular(4, 0, 4),
        bh.axis.Regular(3, 0, 3),
        storage=bh.storage.DoubleSparse(),
    )
    data = to_uhi(h)
    data["storage"]["index"] = np.array([[1, 2, 1], [3, 3, 3]])
    data["storage"]["values"] = np.array(values)
    with pytest.raises(ValueError, match="duplicate"):
        from_uhi(data)


@all_sparse
def test_uhi_densified_restores_dense(sparse_storage, dense_storage, w, s):
    uhi_io = pytest.importorskip("uhi.io")
    sparse, dense = _storage_pair(sparse_storage, dense_storage, w, s)
    # from_sparse removes the index but keeps the sparse writer_info.
    data = uhi_io.from_sparse(to_uhi(sparse))
    assert "index" not in data["storage"]
    result = from_uhi(data)
    assert result.storage_type is dense_storage
    _assert_matches_dense(result, from_uhi(to_uhi(dense)))


@all_sparse
@pytest.mark.parametrize("through_json", [False, True])
def test_uhi_rank_zero(sparse_storage, dense_storage, w, s, through_json):
    uhi_io = pytest.importorskip("uhi.io")
    sparse, dense = _storage_pair(sparse_storage, dense_storage, w, s)
    for h, expected in (
        (sparse.project(), dense.project()),
        (bh.Histogram(storage=sparse_storage()), bh.Histogram(storage=dense_storage())),
    ):
        data = to_uhi(h)
        # UHI has no sparse form for rank zero; the cell is a scalar.
        assert "index" not in data["storage"]
        assert np.shape(data["storage"]["values"]) == ()
        assert uhi_io.from_sparse(data) is data
        if through_json:
            data = json.loads(json.dumps(data, default=lambda x: x.tolist()))
        result = from_uhi(data)
        assert result.storage_type is sparse_storage
        assert result.ndim == 0
        _assert_matches_dense(result, from_uhi(to_uhi(expected)))


@pytest.mark.parametrize(
    "storage", [bh.storage.MeanSparse, bh.storage.WeightedMeanSparse]
)
@pytest.mark.parametrize(
    ("x", "weight"),
    [
        pytest.param([0, 2, 1, 3], [10, 10, 1, -1], id="short"),
        pytest.param(np.arange(45), [1, -1] * 20 + [10] * 5, id="long"),
    ],
)
def test_mean_merge_with_cancelling_weights(storage, x, weight):
    # The sum of weights is zero part way through the merge for some cell
    # orders, and the hash order must not decide the result.
    x = np.asarray(x)
    weight = np.asarray(weight, dtype=float)
    sample = x + 1.0
    h = bh.Histogram(
        bh.axis.Regular(len(x), 0, len(x)), bh.axis.Integer(0, 2), storage=storage()
    )
    for column in (0, 1):
        h.fill(x + 0.5, column, weight=weight, sample=sample)

    sum_w = weight.sum()
    mean = (weight * sample).sum() / sum_w
    denom = sum_w - 1
    if storage is bh.storage.WeightedMeanSparse:
        denom = sum_w - (weight**2).sum() / sum_w
    variance = (weight * (sample - mean) ** 2).sum() / denom

    column = h[:, 0:1:sum]
    total = column.sum()
    assert total.value == pytest.approx(mean)
    assert total.variance == pytest.approx(variance)
    for merged in (
        h.project(1),
        h[sum, :],
        h[:: bh.rebin(len(x)), :],
        column.project(),
    ):
        cells = merged.to_coo()[1]
        assert cells.value == pytest.approx(mean)
        assert cells.variance == pytest.approx(variance)


def _best_times(make_a, make_b, run, repeat=7):
    """Shortest times of run(make_a()) and run(make_b()); make is not timed.

    The runs alternate, so load on a shared CI machine affects both.
    """
    best = [float("inf"), float("inf")]
    for _ in range(repeat):
        for i, make in enumerate((make_a, make_b)):
            arg = make()
            start = time.perf_counter()
            run(arg)
            best[i] = min(best[i], time.perf_counter() - start)
    return best


def _filled_3d(n=500_000, *, growth=False):
    rng = np.random.default_rng(42)
    axes = [bh.axis.Regular(1000, 0, 1) for _ in range(2)]
    axes.append(bh.axis.IntCategory([0], growth=growth))
    h = bh.Histogram(*axes, storage=bh.storage.DoubleSparse())
    return h.fill(*rng.random((2, n)), 0)


# Cells come out of a map in hash order. Inserting them in that order into a
# map that has to rehash on the way is superlinear, so each test compares with
# the same inserts into a map that already has the capacity.


def test_from_coo_reserves():
    h = _filled_3d()
    indices, values = h._hist._to_coo(True)

    def from_coo(target):
        target._hist._from_coo(indices, values, True)

    fresh, sized = _best_times(
        lambda: bh.Histogram(*h.axes, storage=h.storage_type()),
        lambda: h.copy().reset(),
        from_coo,
    )
    assert fresh < 5 * sized


@pytest.mark.parametrize("op", [operator.iadd, operator.isub])
def test_inplace_merge_reserves(op):
    h = _filled_3d()

    def merge(target):
        op(target, h)

    fresh, sized = _best_times(
        lambda: bh.Histogram(*h.axes, storage=h.storage_type()),
        lambda: h.copy().reset(),
        merge,
    )
    assert fresh < 5 * sized


def test_growing_merge_reserves():
    h = _filled_3d(growth=True)
    # A new category on the last axis keeps the keys, and so the hash order.
    other = bh.Histogram(*h.axes, storage=h.storage_type()).fill(0.5, 0.5, 1)

    def merge(target):
        target += h

    grown, sized = _best_times(other.copy, lambda: h.copy().reset(), merge)
    # About 2x with the reserve, about 20x without it.
    assert grown < 8 * sized


def test_densify_too_large_points_to_to_coo():
    # More cells than the address space can hold as doubles.
    rank = 5 if sys.maxsize > 2**32 else 3
    axes = [bh.axis.Regular(1000, 0, 1) for _ in range(rank)]
    h = bh.Histogram(*axes, storage=bh.storage.DoubleSparse())
    h.fill(*[[0.5]] * rank)
    for densify in (h.values, h.variances, h.counts, h.to_numpy):
        with pytest.raises(MemoryError, match="to_coo"):
            densify()


# The NumPy functions have no sample argument.
@pytest.mark.parametrize(
    ("sparse_storage", "dense_storage", "w", "s"),
    [p for p in SPARSE_STORAGES if not p.values[3]],
)
def test_numpy_functions_densify(sparse_storage, dense_storage, w, s):
    assert not s
    rng = np.random.default_rng(3)
    x, y = rng.random((2, 50))
    weights = rng.random(50) if w else None
    kwargs = {"bins": 4, "range": ((0, 1), (0, 1)), "weights": weights}

    sparse, *sparse_edges = bh.numpy.histogram2d(
        x, y, storage=sparse_storage(), **kwargs
    )
    dense, *dense_edges = bh.numpy.histogram2d(x, y, storage=dense_storage(), **kwargs)
    assert type(sparse) is type(dense)
    assert sparse.shape == dense.shape
    for name in dense.dtype.names or [...]:
        np.testing.assert_allclose(sparse[name], dense[name])
    for sparse_edge, dense_edge in zip(sparse_edges, dense_edges, strict=True):
        assert_array_equal(sparse_edge, dense_edge)


@pytest.mark.parametrize("flow", [False, True])
def test_to_coo_sort(flow):
    rng = np.random.default_rng(5)
    h = bh.Histogram(
        bh.axis.Regular(20, 0, 1),
        bh.axis.Regular(30, 0, 1),
        bh.axis.Integer(0, 4),
        storage=bh.storage.WeightSparse(),
    )
    h.fill(*rng.normal(0.5, 0.4, (2, 500)), rng.integers(-1, 6, 500))

    indices, values = h.to_coo(flow=flow, sort=True)
    dense = h.values(flow=flow)
    # The order of numpy.nonzero: the first axis changes slowest.
    expected = np.nonzero(dense)
    for got, want in zip(indices, expected, strict=True):
        assert_array_equal(got, want)
    assert isinstance(values, bh.view.WeightedSumView)
    np.testing.assert_allclose(values.value, dense[expected])

    unsorted = h.to_coo(flow=flow)
    assert sorted(zip(*unsorted[0], strict=True)) == list(zip(*indices, strict=True))


def test_to_coo_sort_rank_zero():
    h = bh.Histogram(bh.axis.Regular(5, 0, 5), storage=bh.storage.DoubleSparse())
    h.fill([1.5, 2.5])
    indices, values = h.project().to_coo(sort=True)
    assert indices == ()
    assert_array_equal(values, [2.0])
