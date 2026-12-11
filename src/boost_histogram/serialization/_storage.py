from __future__ import annotations

__lazy_modules__ = {"numpy", "typing"}

import functools
from typing import Any

import numpy as np

from .. import storage

__all__ = [
    "_data_from_dict",
    "_storage_from_dict",
    "_storage_to_dict",
    "_storage_type_to_str",
]


def __dir__() -> list[str]:
    return __all__


_SPARSE_STORAGES = (
    storage.DoubleSparse,
    storage.Int64Sparse,
    storage.WeightSparse,
    storage.MeanSparse,
    storage.WeightedMeanSparse,
)

_SPARSE_BY_TYPE: dict[str, type[storage.Storage]] = {
    "int": storage.Int64Sparse,
    "double": storage.DoubleSparse,
    "weighted": storage.WeightSparse,
    "mean": storage.MeanSparse,
    "weighted_mean": storage.WeightedMeanSparse,
}

# Storages that UHI cannot tell apart from a plain one; restored by name from
# the writer_info.
_EXACT_STORAGES: dict[str, type[storage.Storage]] = {
    cls.__name__: cls
    for cls in (storage.AtomicInt64, storage.Unlimited, *_SPARSE_STORAGES)
}


def _storage_type_to_str(_storage: storage.Storage, /) -> str:
    """Return the canonical storage type string for a storage object."""
    match _storage:
        case storage.Int64() | storage.Int64Sparse():
            return "int"
        case storage.Double() | storage.DoubleSparse():
            return "double"
        case storage.AtomicInt64():
            return "int"
        case storage.Unlimited():
            return "double"
        case storage.Weight() | storage.WeightSparse():
            return "weighted"
        case storage.Mean() | storage.MeanSparse():
            return "mean"
        case storage.WeightedMean() | storage.WeightedMeanSparse():
            return "weighted_mean"
        case _:
            raise TypeError(f"Unsupported storage type: {_storage}")


@functools.singledispatch
def _storage_to_dict(_storage: storage.Storage, /, data: Any) -> dict[str, Any]:  # noqa: ARG001
    """Convert a storage to a dictionary."""
    msg = f"Unsupported storage type: {_storage}"
    raise TypeError(msg)


@_storage_to_dict.register(storage.Int64)
@_storage_to_dict.register(storage.Double)
@_storage_to_dict.register(storage.Int64Sparse)
@_storage_to_dict.register(storage.DoubleSparse)
def _(
    _storage: storage.Int64
    | storage.Double
    | storage.Int64Sparse
    | storage.DoubleSparse,
    /,
    data: Any,
) -> dict[str, Any]:
    return {"type": _storage_type_to_str(_storage), "values": data}


@_storage_to_dict.register(storage.AtomicInt64)
@_storage_to_dict.register(storage.Unlimited)
def _(
    _storage: storage.AtomicInt64 | storage.Unlimited,
    /,
    data: Any,
) -> dict[str, Any]:
    # AtomicInt64's view is always int64 and Unlimited's view is always
    # converted to double (see make_buffer in histogram.hpp), so the type
    # follows directly from the storage type.
    return {"type": _storage_type_to_str(_storage), "values": data}


@_storage_to_dict.register(storage.Weight)
@_storage_to_dict.register(storage.WeightSparse)
def _(_storage: storage.Weight | storage.WeightSparse, /, data: Any) -> dict[str, Any]:
    return {
        "type": _storage_type_to_str(_storage),
        "values": data.value,
        "variances": data.variance,
    }


@_storage_to_dict.register(storage.Mean)
@_storage_to_dict.register(storage.MeanSparse)
def _(_storage: storage.Mean | storage.MeanSparse, /, data: Any) -> dict[str, Any]:
    return {
        "type": _storage_type_to_str(_storage),
        "counts": data.count,
        "values": data.value,
        "variances": data.variance,
    }


@_storage_to_dict.register(storage.WeightedMean)
@_storage_to_dict.register(storage.WeightedMeanSparse)
def _(
    _storage: storage.WeightedMean | storage.WeightedMeanSparse, /, data: Any
) -> dict[str, Any]:
    return {
        "type": _storage_type_to_str(_storage),
        "sum_of_weights": data.sum_of_weights,
        "sum_of_weights_squared": data.sum_of_weights_squared,
        "values": data.value,
        "variances": data.variance,
    }


def _storage_from_dict(
    data: dict[str, Any], writer_info: dict[str, Any] | None = None, /
) -> storage.Storage:
    """Convert a dictionary to a storage object."""
    # If loading a boost-histogram, we can load the exact original type
    # Check both the main writer_info (new location) and storage writer_info (old location)
    orig_type = ""
    if writer_info:
        orig_type = writer_info.get("boost-histogram", {}).get("storage_type", "")
    if not orig_type:
        orig_type = (
            data.get("writer_info", {}).get("boost-histogram", {}).get("orig_type", "")
        )

    storage_type = data["type"]
    # UHI marks sparse storage with an index array
    if "index" in data:
        if storage_type not in _SPARSE_BY_TYPE:
            raise TypeError(f"Unsupported sparse storage type: {storage_type}")
        return _SPARSE_BY_TYPE[storage_type]()

    if orig_type in _EXACT_STORAGES:
        return _EXACT_STORAGES[orig_type]()

    if storage_type == "int":
        return storage.Int64()
    if storage_type == "double":
        return storage.Double()
    if storage_type == "weighted":
        return storage.Weight()
    if storage_type == "mean":
        return storage.Mean()
    if storage_type == "weighted_mean":
        return storage.WeightedMean()

    raise TypeError(f"Unsupported storage type: {storage_type}")


def _data_from_dict(data: dict[str, Any], /) -> np.typing.NDArray[Any]:
    """Convert a dictionary to data."""
    storage_type = data["type"]

    if storage_type in {"int", "double"}:
        return data["values"]  # type: ignore[no-any-return]
    if storage_type == "weighted":
        return np.stack([data["values"], data["variances"]], axis=-1)
    if storage_type == "mean":
        return np.stack([data["counts"], data["values"], data["variances"]], axis=-1)
    if storage_type == "weighted_mean":
        return np.stack(
            [
                data["sum_of_weights"],
                data["sum_of_weights_squared"],
                data["values"],
                data["variances"],
            ],
            axis=-1,
        )

    raise TypeError(f"Unsupported storage type: {storage_type}")
