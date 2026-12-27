from __future__ import annotations

__lazy_modules__ = {
    "collections.abc",
    "contextlib",
    f"{__spec__.parent}",
    f"{__spec__.parent}.histogram",
}

import contextlib
import typing
from collections.abc import Sequence
from typing import Any

if typing.TYPE_CHECKING:
    from numpy.typing import ArrayLike
else:
    ArrayLike = object

import numpy as np

from . import axis as _axis
from . import storage as _storage
from .histogram import Histogram, _numpy_compatible_edges

__all__ = ("histogram", "histogram2d", "histogramdd")

# pylint: disable=redefined-builtin
# pylint: disable=redefined-outer-name


def __dir__() -> list[str]:
    return list(__all__)


def _outer_edges(a: ArrayLike, rng: tuple[float, float] | None) -> tuple[float, float]:
    """
    Compute the outer bin edges, following ``numpy.lib._histograms_impl._get_outer_edges``.
    """
    if rng is not None:
        first_edge, last_edge = rng
        if first_edge > last_edge:
            raise ValueError("max must be larger than min in range parameter.")
        if not (np.isfinite(first_edge) and np.isfinite(last_edge)):
            raise ValueError(
                f"supplied range of [{first_edge}, {last_edge}] is not finite"
            )
    elif np.size(a) == 0:
        # No data, so no range can be found; NumPy uses 0-1 here.
        first_edge, last_edge = 0.0, 1.0
    else:
        first_edge, last_edge = np.amin(a), np.amax(a)
        if not (np.isfinite(first_edge) and np.isfinite(last_edge)):
            raise ValueError(
                f"autodetected range of [{first_edge}, {last_edge}] is not finite"
            )

    # Expand an empty range to avoid a division by zero
    if first_edge == last_edge:
        first_edge -= 0.5
        last_edge += 0.5

    return first_edge, last_edge


def histogramdd(
    a: tuple[ArrayLike, ...],
    bins: int | tuple[int, ...] | tuple[np.typing.NDArray[Any], ...] = 10,
    range: Sequence[tuple[float, float] | None] | None = None,
    normed: None = None,
    weights: ArrayLike | None = None,
    density: bool = False,
    *,
    histogram: type[Histogram[Any]] | None = None,
    storage: _storage.Storage | None = None,
    threads: int | None = None,
) -> Any:
    if storage is None:
        storage = _storage.Double()
    cls: type[Histogram[Any]] = Histogram if histogram is None else histogram

    if normed is not None:
        raise KeyError(
            "normed=True is not recommended for use in NumPy, and is not supported in boost-histogram; use density=True instead"
        )
    if density and histogram is not None:
        raise KeyError(
            "boost-histogram does not support the density keyword when returning a boost-histogram object"
        )

    # Odd NumPy design here. Oh well. A 1D array is N samples of one dimension,
    # while an ND array has one sample per row.
    if isinstance(a, np.ndarray):  # type: ignore[unreachable]
        a = np.atleast_2d(a) if a.ndim == 1 else a.T  # type: ignore[unreachable]
    elif len(a) > 0 and np.ndim(a[0]) == 0:
        a = (np.asarray(a),)

    rank = len(a)

    # Each coordinate vector has one entry per sample. Check before fill can
    # broadcast a scalar weight or flatten a column of weights.
    if weights is not None and rank:
        expected_shape = np.shape(a[0])
        if isinstance(storage, _storage.MultiCell):
            expected_shape += (storage.nelem,)
        # NumPy skips weight validation for empty samples.
        if expected_shape[0] and np.shape(weights) != expected_shape:
            raise ValueError(f"weights should have shape {expected_shape}.")

    # Integer bins: all the same
    with contextlib.suppress(TypeError):
        bins = (int(bins),) * rank  # type: ignore[arg-type]
    assert not isinstance(bins, int)
    if len(bins) != rank:
        raise ValueError(
            "The dimension of bins must be equal to the dimension of the sample x."
        )

    # Single None -> list of Nones
    if range is None:
        range = (None,) * rank
    elif len(range) != rank:
        raise ValueError("range argument must have one entry per dimension")

    axs: list[_axis.Axis] = []
    # Edges as given by the user; None for Regular axes
    user_edges: list[np.typing.NDArray[Any] | None] = []
    for n, (b, r) in enumerate(zip(bins, range, strict=True)):
        if np.issubdtype(type(b), np.integer):
            start, stop = _outer_edges(a[n], r)
            new_ax = _axis.Regular(
                typing.cast(int, b), start, stop, underflow=False, overflow=False
            )
            axs.append(new_ax)
            user_edges.append(None)
        else:
            orig: np.typing.NDArray[Any] = np.array(b, dtype=np.double)
            barr = orig.copy()
            # Include the last edge in the last bin, as NumPy does
            # Without an overflow bin the variable axis includes its final edge.
            overflow = not np.isposinf(barr[-1])
            with np.errstate(over="ignore"):
                barr[-1] = np.nextafter(barr[-1], np.inf)
            axs.append(_axis.Variable(barr, overflow=overflow))
            user_edges.append(orig)

    hist = cls(*axs, storage=storage).fill(*a, weight=weights, threads=threads)

    if histogram is not None:
        return hist

    # The axis edges are one ulp wider at the end, so use the user edges
    edges = [
        _numpy_compatible_edges(hist._hist.axis(i), False) if e is None else e
        for i, e in enumerate(user_edges)
    ]

    if density:
        result = values = hist.values()
        # Divide by one axis at a time, as NumPy does; the bin volume can overflow
        for widths in np.ix_(*(np.diff(e) for e in edges)):
            result = result / widths
        return result / np.sum(values), edges

    # Note: this is view=True since users have to ask explicitly for special
    # storages, so view=False would throw away part of what they are asking
    # for. Users can use a histogram return type if they need view=False.
    # A sparse storage has no view, so it gives a dense copy.
    return hist._view_or_dense(False), edges


def histogram2d(
    x: ArrayLike,
    y: ArrayLike,
    bins: int | tuple[int, int] = 10,
    range: Sequence[tuple[float, float] | None] | None = None,
    normed: None = None,
    weights: ArrayLike | None = None,
    density: bool = False,
    *,
    histogram: type[Histogram[Any]] | None = None,
    storage: _storage.Storage | None = None,
    threads: int | None = None,
) -> Any:
    if storage is None:
        storage = _storage.Double()

    # NumPy shares a single edge array between both axes, but only if it is not
    # one or two entries long (those are read as per-axis bin counts).
    try:
        n_bins = len(bins)  # type: ignore[arg-type]
    except TypeError:
        n_bins = 1
    if n_bins not in {1, 2}:
        edges = np.asarray(bins)
        bins = (edges, edges)  # type: ignore[assignment]

    result = histogramdd(
        (x, y),
        bins,
        range,
        normed,
        weights,
        density,
        histogram=histogram,
        storage=storage,
        threads=threads,
    )

    if not isinstance(result, tuple):
        return result

    data, (edgesx, edgesy) = result
    return data, edgesx, edgesy


def histogram(
    a: ArrayLike,
    bins: int | str | np.typing.NDArray[Any] = 10,
    range: tuple[float, float] | None = None,
    normed: None = None,
    weights: ArrayLike | None = None,
    density: bool = False,
    *,
    histogram: type[Histogram[Any]] | None = None,
    storage: _storage.Storage | None = None,
    threads: int | None = None,
) -> Any:
    # numpy 1d histogram returns integers in some cases
    if storage is None:
        storage = (
            _storage.Double()
            if weights is not None or normed or density  # type: ignore[redundant-expr]
            else _storage.Int64()
        )

    # Check before fill can broadcast a scalar weight or flatten the weights.
    shape = np.shape(a)
    # MultiCell weights have the cells as an extra last dimension.
    multi_cell = isinstance(storage, _storage.MultiCell)
    if weights is not None:
        weights_shape = np.shape(weights)
        if (weights_shape[:-1] if multi_cell else weights_shape) != shape:
            raise ValueError("weights should have the same shape as a.")

    # Unlike histogramdd, np.histogram treats every entry as a 1D sample.
    if len(shape) > 1:
        if weights is not None:
            weights = np.reshape(
                weights, (-1, np.shape(weights)[-1]) if multi_cell else -1
            )
        a = np.ravel(a)

    if isinstance(bins, str):
        bins = np.histogram_bin_edges(a, bins, range, weights)

    # histogramdd turns a scalar sample into a one-element vector.
    if not shape and weights is not None:
        weights = np.atleast_1d(weights)

    # TODO: make sure all types work at runtime (type ignore below)
    # I think it's safe and the union is in the wrong place
    result = histogramdd(
        (a,),
        (bins,),  # type: ignore[arg-type]
        (range,),
        normed,
        weights,
        density,
        histogram=histogram,
        storage=storage,
        threads=threads,
    )
    if not isinstance(result, tuple):
        return result

    data, (edges,) = result
    return data, edges


# Process docstrings
# TODO: make this a decorator
for f, np_f in zip(
    (histogram, histogram2d, histogramdd),
    (np.histogram, np.histogram2d, np.histogramdd),
    strict=False,
):
    H = """\
    Return a boost-histogram object using the same arguments as numpy's {}.
    This does not support the deprecated normed=True argument. Three extra
    arguments are added: histogram=bh.Histogram will enable object based
    output, storage=bh.storage.* lets you set the storage used, and threads=int
    lets you set the number of threads to fill with (0 for auto, None for 1).
    """

    f.__doc__ = H.format(np_f.__name__) + (np_f.__doc__ or "")
