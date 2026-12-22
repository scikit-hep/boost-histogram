from __future__ import annotations

__lazy_modules__ = {
    "copy",
    "numpy",
    f"{(__spec__.parent or '').rsplit('.', 1)[0]}",
    f"{(__spec__.parent or '').rsplit('.', 1)[0]}.view",
    f"{__spec__.parent}._axis",
    f"{__spec__.parent}._common",
    f"{__spec__.parent}._storage",
}

import copy
from typing import Any, TypeVar

import numpy as np

# pylint: disable-next=import-error
from .. import histogram, version
from ..view import _to_view
from ._axis import _axis_from_dict, _axis_to_dict
from ._common import serialize_metadata
from ._storage import (
    _EXACT_STORAGES,
    _SPARSE_STORAGES,
    _data_from_dict,
    _storage_from_dict,
    _storage_to_dict,
    _storage_type_to_str,
)

__all__ = ["from_uhi", "remove_writer_info", "to_uhi"]


def __dir__() -> list[str]:
    return __all__


def _storage_has_data_keys(storage_data: dict[str, Any], storage_type: str) -> bool:
    """
    Check if storage data dict has the required keys for the given storage type.

    Returns True if all required data keys are present, False if it's structure-only.
    Raises ValueError if required keys are missing (malformed/partial data).
    """
    match storage_type:
        case "int" | "double":
            required_keys = {"values"}
        case "weighted":
            required_keys = {"values", "variances"}
        case "mean":
            required_keys = {"counts", "values", "variances"}
        case "weighted_mean":
            required_keys = {
                "sum_of_weights",
                "sum_of_weights_squared",
                "values",
                "variances",
            }
        case _:
            msg = f"Unknown storage type: {storage_type}"
            raise ValueError(msg)

    present_keys = required_keys & set(storage_data.keys())

    if not present_keys:
        return False

    if present_keys != required_keys:
        missing = required_keys - present_keys
        msg = f"{storage_type.capitalize()} storage missing required keys: {missing}"
        raise ValueError(msg)

    return True


def to_uhi(
    h: histogram.Histogram[Any], /, *, keep_storage: bool = True
) -> dict[str, Any]:
    """Convert an Histogram to a dictionary."""

    # Convert the histogram to a dictionary
    writer_info = {"boost-histogram": {"version": version.version}}

    # The storage_type property does a subclass-walking cast on every access,
    # so look it up once; the storage instance (which for MultiCell carries the
    # real nelem) serves for dispatch and error messages.
    storage_type = h.storage_type
    storage_obj = h.storage

    # Store storage type info for types that serialize as a plain int/double, so
    # the exact storage can be restored (AtomicInt64, Unlimited, sparse ones).
    storage_type_str = _storage_type_to_str(storage_obj)
    is_sparse = issubclass(storage_type, _SPARSE_STORAGES)
    exact_name = next(
        (n for n, c in _EXACT_STORAGES.items() if issubclass(storage_type, c)), None
    )
    if exact_name is not None:
        writer_info["boost-histogram"]["storage_type"] = exact_name

    data = {
        "uhi_schema": 1,
        "writer_info": writer_info,
        "axes": [_axis_to_dict(axis) for axis in h.axes],
    }
    if not keep_storage:
        data["storage"] = {"type": storage_type_str}
    elif is_sparse and not h.axes:
        # UHI has no sparse form for rank zero; write the one cell as a scalar.
        data["storage"] = _storage_to_dict(storage_obj, h._densify(flow=True))
    elif is_sparse:
        # Sparse storage has no dense view; write the filled cells in the UHI
        # sparse form. UHI indices include the flow bins.
        index, values = h._hist._to_coo(True)  # type: ignore[attr-defined]
        data["storage"] = {
            **_storage_to_dict(storage_obj, _to_view(values)),
            "index": index,
        }
    else:
        data["storage"] = _storage_to_dict(storage_obj, h.view(flow=True))
    # _variance_known is internal Histogram state, not user metadata
    public_dict = {k: v for k, v in h.__dict__.items() if k != "_variance_known"}
    data["metadata"] = serialize_metadata(public_dict)

    return data


def from_uhi(data: dict[str, Any], /) -> histogram.Histogram[Any]:
    """Convert a dictionary to an Histogram."""
    axes = [_axis_from_dict(ax) for ax in data["axes"]]

    storage_data = data["storage"]
    storage_ = _storage_from_dict(storage_data, data.get("writer_info", {}))
    # Validate required keys per storage type before deciding to skip data loading
    has_data_keys = _storage_has_data_keys(storage_data, storage_data["type"])
    # Dense data needs dense storage, also if the writer was sparse (as after
    # uhi.io.from_sparse). Rank zero has one cell and no sparse form.
    if (
        axes
        and has_data_keys
        and "index" not in storage_data
        and isinstance(storage_, _SPARSE_STORAGES)
    ):
        storage_ = _storage_from_dict(storage_data)
    h = histogram.Histogram[Any](*axes, storage=storage_)
    h.__dict__ = dict(data.get("metadata", {}))
    # Not part of the UHI schema; assume known unless the dict says otherwise
    h.__dict__.setdefault("_variance_known", True)

    # Sparse storage is stored as COO (filled cells only) and cannot go through
    # the dense view-based reconstruction below. Scatter the cells back directly.
    if "index" in storage_data or (
        has_data_keys and isinstance(h.storage, _SPARSE_STORAGES)
    ):
        # Without an index, this is the scalar cell of a rank zero histogram.
        indices = np.asarray(storage_data.get("index", ()), dtype=np.intp)
        n_cells = np.size(storage_data["values"])
        # JSON round-trips can collapse a zero-length 2D array to 1D; restore it.
        if indices.ndim == 1:
            indices = indices.reshape(len(h.axes), n_cells)
        # An empty read gives the cell dtype (a record for accumulators).
        cells = np.zeros(n_cells, dtype=h.to_coo()[1].dtype)
        raw_cells = np.asarray(_data_from_dict(storage_data))
        match storage_data["type"]:
            case "mean" | "weighted_mean":
                _set_mean_data(cells, raw_cells)
            case "weighted":
                cells["value"], cells["variance"] = raw_cells.T
            case _:
                cells[:] = raw_cells
        h._hist._from_coo(indices, cells, True)  # type: ignore[attr-defined]
        # After _from_coo, which gives the error for an out of range index.
        if axes and n_cells > 1:
            keys = np.ravel_multi_index(tuple(indices), h.axes.extent)
            if np.unique(keys).size != n_cells:
                raise ValueError("Sparse storage index has duplicate cells")
        return h

    # Check if storage has data (if not, it's a structure-only histogram)
    storage_type = storage_data["type"]
    if not has_data_keys:
        return h

    raw_data = _data_from_dict(storage_data)
    view_shape = h.view(flow=True).shape
    # Reshape raw_data to the expected shape. This is necessary because JSON
    # serialization can collapse empty dimensions (e.g. (5, 0, 0) -> (5, 0)),
    # so we must restore the correct number of dimensions.
    if storage_type in {"weighted", "mean", "weighted_mean"}:
        raw_data = np.asarray(raw_data)
        raw_data = raw_data.reshape(view_shape + raw_data.shape[-1:])
    else:
        raw_data = np.reshape(raw_data, view_shape)
    if storage_type in {"mean", "weighted_mean"}:
        _set_mean_data(h.view(flow=True), raw_data)
    else:
        h[...] = raw_data
    return h


def _set_mean_data(view: Any, raw_data: np.typing.NDArray[Any], /) -> None:
    """
    Fill a mean view from the UHI columns. Deltas are set to 0 where the
    variance is not finite, since it is undefined there.
    """
    *weights, values, variances = np.moveaxis(raw_data, -1, 0)
    if len(weights) == 1:
        (count,) = weights
        view["count"] = count
        denom = count - 1
        deltas_field = "_sum_of_deltas_squared"
    else:
        sum_w, sum_w2 = weights
        view["sum_of_weights"] = sum_w
        view["sum_of_weights_squared"] = sum_w2
        with np.errstate(divide="ignore", invalid="ignore"):
            denom = sum_w - sum_w2 / sum_w
        deltas_field = "_sum_of_weighted_deltas_squared"
    view["value"] = values
    with np.errstate(invalid="ignore"):
        view[deltas_field] = np.where(np.isfinite(variances), variances * denom, 0)


T = TypeVar("T", bound="dict[str, Any]")


def remove_writer_info(obj: T, /, *, library: str | None = "boost-histogram") -> T:
    """
    Removes all ``writer_info`` for a library from a histogram dict, axes dict,
    or storage dict. Makes copies where required, and the outer dictionary is
    always copied.

    Specify a library name, or ``None`` to remove all.
    """

    obj = copy.copy(obj)
    if library is None:
        obj.pop("writer_info", None)
    elif library in obj.get("writer_info", {}):
        obj["writer_info"] = copy.copy(obj["writer_info"])
        del obj["writer_info"][library]

    if "axes" in obj:
        obj["axes"] = [remove_writer_info(ax, library=library) for ax in obj["axes"]]
    if "storage" in obj:
        obj["storage"] = remove_writer_info(obj["storage"], library=library)

    return obj
