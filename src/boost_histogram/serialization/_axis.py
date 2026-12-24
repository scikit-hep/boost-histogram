from __future__ import annotations

__lazy_modules__ = {"typing", f"{__spec__.parent}._common"}

import functools
from typing import Any, cast

from .. import axis
from ._common import serialize_metadata

__all__ = ["_axis_from_dict", "_axis_to_dict"]

# Transformed Regular axes have no portable UHI representation, so they are
# written as a ``variable`` axis (with the transformed edges) for interoperability
# and additionally tagged with the original Regular parameters + transform identity
# under boost-histogram's writer_info, letting us restore the exact axis on read.
# Only transforms we can reconstruct from these names are recorded here. Keyed
# by name, but matched against the actual transform object (via __eq__), not
# its repr - a custom Function transform can share a name with a built-in.
_KNOWN_FUNCTION_TRANSFORMS = {"log": axis.transform.log, "sqrt": axis.transform.sqrt}


def __dir__() -> list[str]:
    return __all__


def _endpoints(ax: axis.Regular | axis.Integer, /) -> tuple[float, float]:
    # value() is typed for all axes; a scalar index here gives a number.
    return cast("float", ax.value(0)), cast("float", ax.value(ax.size))


def _transform_writer_info(ax: axis.Regular, /) -> dict[str, Any]:
    """Capture enough to restore a transformed Regular axis, or {} if it can't
    be round-tripped (e.g. a custom function-pointer transform)."""
    tr = ax.transform
    info: dict[str, Any]
    if isinstance(tr, axis.transform.Pow):
        info = {"transform": "pow", "power": tr.power}
    else:
        name = next(
            (n for n, known in _KNOWN_FUNCTION_TRANSFORMS.items() if tr == known),
            None,
        )
        if name is None:
            return {}
        info = {"transform": name}
    info["bins"] = ax.size
    info["lower"], info["upper"] = _endpoints(ax)
    return info


def _transform_from_writer_info(writer_info: dict[str, Any], /) -> Any:
    """Rebuild a transform from writer_info, or None if the name is unknown."""
    name = writer_info["transform"]
    if name == "pow":
        return axis.transform.Pow(writer_info["power"])
    if name == "log":
        return axis.transform.log
    if name == "sqrt":
        return axis.transform.sqrt
    return None


@functools.singledispatch
def _axis_to_dict(ax: Any, /) -> dict[str, Any]:
    """Convert an axis to a dictionary."""
    raise TypeError(f"Unsupported axis type: {type(ax)}")


@_axis_to_dict.register(axis.Regular)
@_axis_to_dict.register(axis.Integer)
def _(ax: axis.Regular | axis.Integer, /) -> dict[str, Any]:
    """Convert a Regular axis to a dictionary."""

    # value() gives the endpoints without the full edges array, which is very
    # large for the axes that sparse storage permits.
    lower, upper = _endpoints(ax)
    shared = {
        "underflow": ax.traits.underflow,
        "overflow": ax.traits.overflow,
        "circular": ax.traits.circular,
    }

    transform_info: dict[str, Any] = {}

    # Special handling if the axis has a transform
    if isinstance(ax, axis.Regular) and ax.transform is not None:
        data = {
            "type": "variable",
            "edges": ax.edges,
            **shared,
        }
        transform_info = _transform_writer_info(ax)
    elif isinstance(ax, axis.Integer):
        data = {
            "type": "regular",
            "lower": int(lower),
            "upper": int(upper),
            "bins": ax.size,
            **shared,
        }
    else:
        data = {
            "type": "regular",
            "lower": lower,
            "upper": upper,
            "bins": ax.size,
            **shared,
        }

    writer_info: dict[str, Any] = {}
    if isinstance(ax, axis.Integer):
        writer_info["orig_type"] = "Integer"
    if ax.traits.growth:
        writer_info["growth"] = True
    writer_info.update(transform_info)
    if writer_info:
        data["writer_info"] = {"boost-histogram": writer_info}

    metadata = serialize_metadata(ax.__dict__)
    if metadata:
        data["metadata"] = metadata

    return data


@_axis_to_dict.register
def _(ax: axis.Variable, /) -> dict[str, Any]:
    """Convert a Variable or Integer axis to a dictionary."""
    data = {
        "type": "variable",
        "edges": ax.edges,
        "underflow": ax.traits.underflow,
        "overflow": ax.traits.overflow,
        "circular": ax.traits.circular,
    }

    if ax.traits.growth:
        data["writer_info"] = {"boost-histogram": {"growth": True}}

    metadata = serialize_metadata(ax.__dict__)
    if metadata:
        data["metadata"] = metadata

    return data


@_axis_to_dict.register
def _(ax: axis.IntCategory, /) -> dict[str, Any]:
    """Convert an IntCategory axis to a dictionary."""
    data = {
        "type": "category_int",
        "categories": list(ax),
        "flow": ax.traits.overflow,
    }

    if ax.traits.growth:
        data["writer_info"] = {"boost-histogram": {"growth": True}}

    metadata = serialize_metadata(ax.__dict__)
    if metadata:
        data["metadata"] = metadata

    return data


@_axis_to_dict.register
def _(ax: axis.StrCategory, /) -> dict[str, Any]:
    """Convert a StrCategory axis to a dictionary."""
    data = {
        "type": "category_str",
        "categories": list(ax),
        "flow": ax.traits.overflow,
    }

    if ax.traits.growth:
        data["writer_info"] = {"boost-histogram": {"growth": True}}

    metadata = serialize_metadata(ax.__dict__)
    if metadata:
        data["metadata"] = metadata

    return data


@_axis_to_dict.register
def _(ax: axis.Boolean, /) -> dict[str, Any]:
    """Convert a Boolean axis to a dictionary."""
    data: dict[str, Any] = {
        "type": "boolean",
    }

    metadata = serialize_metadata(ax.__dict__)
    if metadata:
        data["metadata"] = metadata

    return data


def _axis_from_dict(data: dict[str, Any], /) -> axis.Axis:
    writer_info = data.get("writer_info", {}).get("boost-histogram", {})
    orig_type = writer_info.get("orig_type", "")
    if orig_type == "Integer":
        if data["upper"] - data["lower"] != data["bins"]:
            msg = (
                "Invalid Integer axis: bins "
                f"({data['bins']}) must equal upper - lower "
                f"({data['upper']} - {data['lower']} = {data['upper'] - data['lower']})"
            )
            raise ValueError(msg)
        return axis.Integer(
            data["lower"],
            data["upper"],
            underflow=data["underflow"],
            overflow=data["overflow"],
            circular=data["circular"],
            growth=writer_info.get("growth", False),
            __dict__=data.get("metadata"),
        )

    # A transformed Regular axis is stored as a variable axis plus the original
    # Regular parameters; restore it if we recognize the transform.
    if writer_info.get("transform"):
        transform_obj = _transform_from_writer_info(writer_info)
        if transform_obj is not None:
            return axis.Regular(
                writer_info["bins"],
                writer_info["lower"],
                writer_info["upper"],
                transform=transform_obj,
                __dict__=data.get("metadata"),
            )

    hist_type = data["type"]
    if hist_type == "regular":
        return axis.Regular(
            data["bins"],
            data["lower"],
            data["upper"],
            underflow=data["underflow"],
            overflow=data["overflow"],
            circular=data["circular"],
            growth=writer_info.get("growth", False),
            __dict__=data.get("metadata"),
        )
    if hist_type == "variable":
        return axis.Variable(
            data["edges"],
            underflow=data["underflow"],
            overflow=data["overflow"],
            circular=data["circular"],
            growth=writer_info.get("growth", False),
            __dict__=data.get("metadata"),
        )
    if hist_type == "category_int":
        return axis.IntCategory(
            data["categories"],
            overflow=data["flow"],
            growth=writer_info.get("growth", False),
            __dict__=data.get("metadata"),
        )
    if hist_type == "category_str":
        return axis.StrCategory(
            data["categories"],
            overflow=data["flow"],
            growth=writer_info.get("growth", False),
            __dict__=data.get("metadata"),
        )
    if hist_type == "boolean":
        return axis.Boolean(__dict__=data.get("metadata"))

    raise TypeError(f"Unsupported axis type: {hist_type}")
