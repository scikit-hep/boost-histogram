from __future__ import annotations

import copy
import json
import operator
import sys
import warnings
from pickle import dumps, loads

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import boost_histogram as bh
from boost_histogram import _core
from boost_histogram.serialization import from_uhi, to_uhi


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


def test_to_coo_requires_sparse():
    h = bh.Histogram(bh.axis.Regular(5, 0, 5), storage=bh.storage.Double())
    with pytest.raises(TypeError, match="sparse"):
        h.to_coo()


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
    assert data["storage"]["sparse"] is True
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

    def to_jsonable(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: to_jsonable(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [to_jsonable(v) for v in obj]
        return obj

    data = json.loads(json.dumps(to_jsonable(to_uhi(h))))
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
    with pytest.raises(TypeError, match="buffer"):
        h[0] = 1.0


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


def _mixed_axes_hist():
    h = bh.Histogram(
        bh.axis.Regular(5, 0, 5),
        bh.axis.IntCategory([10, 20, 30]),
        storage=bh.storage.DoubleSparse(),
    )
    h.fill([1.5, 1.5, 3.5], [10, 10, 30])
    return h


def test_mixed_int_slice_indexing_raises():
    """Mixed integer + slice indexing routes through .view() and raises."""
    h = _mixed_axes_hist()
    with pytest.raises(TypeError, match=r"to_coo|sparse"):
        _ = h[2, :]


def test_list_pick_indexing_raises():
    """Categorical list selection routes through .view() and raises."""
    h = _mixed_axes_hist()
    # The list-pick path is experimental and warns before it reaches the view.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(TypeError, match=r"to_coo|sparse"):
            _ = h[:, [0, 2]]


def test_vectorized_array_indexing_raises():
    h = bh.Histogram(bh.axis.Regular(5, 0, 5), storage=bh.storage.DoubleSparse())
    h.fill([1.5, 3.5])
    with pytest.raises(TypeError, match=r"to_coo|sparse"):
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
