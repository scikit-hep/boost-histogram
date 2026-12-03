# bh.sum is just the Python sum, so from boost_histogram import * is safe (but
# not recommended)
from __future__ import annotations

__lazy_modules__ = {
    "collections.abc",
    "copy",
    "numpy",
    "operator",
    f"{__spec__.parent}.typing",
}

import copy
import math
import operator
from builtins import sum
from collections.abc import Sequence
from typing import TYPE_CHECKING, Self, TypeVar

import numpy as np

if TYPE_CHECKING:
    from uhi.typing.plottable import PlottableAxis

from .typing import AxisLike

__all__ = ("Locator", "Slicer", "at", "loc", "overflow", "rebin", "sum", "underflow")


def Slicer() -> np.lib._index_tricks_impl.IndexExpression:
    """
    It is encouraged to use ``np.s_`` directly instead of this function:

        h[{0: np.s_[::bh.rebin(2)]}]   # rebin axis 0 by two

    This is provided for backward compatibility.
    """
    return np.s_


T = TypeVar("T", bound="Locator")


class Locator:
    __slots__ = ("offset",)
    NAME = ""

    def __init__(self, offset: int = 0) -> None:
        if not isinstance(offset, int):
            raise TypeError("The offset must be an integer")

        self.offset: int = offset

    def __add__(self, offset: int) -> Self:
        other = copy.copy(self)
        other.offset += offset
        return other

    def __sub__(self, offset: int) -> Self:
        other = copy.copy(self)
        other.offset -= offset
        return other

    def _print_self_(self) -> str:
        return ""

    def __repr__(self) -> str:
        s = self.NAME or self.__class__.__name__
        s += self._print_self_()
        if self.offset != 0:
            s += " + " if self.offset > 0 else " - "
            s += str(abs(self.offset))
        return s


class loc(Locator):
    __slots__ = ("value",)

    def __init__(self, value: str | float, offset: int = 0) -> None:
        super().__init__(offset)
        self.value: str | float = value

    def _print_self_(self) -> str:
        return f"({self.value})"

    def __call__(self, axis: AxisLike) -> int:
        return axis.index(self.value) + self.offset


class Underflow(Locator):
    __slots__ = ()
    NAME = "underflow"

    def __call__(self, axis: AxisLike) -> int:  # noqa: ARG002
        return -1 + self.offset


underflow = Underflow()


class Overflow(Locator):
    __slots__ = ()
    NAME = "overflow"

    def __call__(self, axis: AxisLike) -> int:
        return len(axis) + self.offset


overflow = Overflow()


class at:
    __slots__ = ("value",)

    def __init__(self, value: int) -> None:
        self.value: int = value

    def __call__(self, axis: AxisLike) -> int:  # noqa: ARG002
        return self.value


def _matches_rebin_endpoint(value: float, edges: np.typing.NDArray[np.float64]) -> bool:
    endpoint = float(edges[0])
    if value == endpoint:
        return True
    if len(edges) < 2 or math.nextafter(endpoint, value) != value:
        return False
    # Even one floating-point step can reach the next bin on a narrow axis.
    return abs(float(value) - endpoint) < abs(float(edges[1]) - endpoint) / 2


class rebin:
    __slots__ = (
        "axis",
        "edges",
        "factor",
        "groups",
    )

    def __init__(
        self,
        factor_or_axis: int | PlottableAxis | None = None,
        /,
        *,
        factor: int | None = None,
        groups: Sequence[int] | None = None,
        edges: Sequence[int | float] | None = None,
        axis: PlottableAxis | None = None,
    ) -> None:
        # bool is a subclass of int, but is not a sensible rebin factor
        if isinstance(factor_or_axis, bool):
            raise TypeError("The factor must be an integer, not a bool")
        if isinstance(factor_or_axis, int):
            factor = factor_or_axis
        elif factor_or_axis is not None:
            try:
                # Accept any other integer-like type (e.g. NumPy integers).
                factor = operator.index(factor_or_axis)  # type: ignore[arg-type]
            except TypeError:
                axis = factor_or_axis

        total_args = sum(i is not None for i in [factor, groups, edges])
        if total_args != 1 and axis is None:
            raise ValueError("Exactly one argument should be provided")
        if factor is not None and axis is not None:
            msg = "A factor cannot be combined with an axis; use groups= or edges= with axis= instead"
            raise ValueError(msg)

        self.groups: Sequence[int] | None = groups
        self.edges: Sequence[int | float] | None = edges
        self.axis: PlottableAxis | None = axis
        self.factor: int | None = factor

    def __repr__(self) -> str:
        repr_str = f"{self.__class__.__name__}"
        args: dict[str, int | Sequence[int | float] | PlottableAxis | None] = {
            "factor": self.factor,
            "groups": self.groups,
            "edges": self.edges,
            "axis": self.axis,
        }
        for k, v in args.items():
            if v is not None:
                return_str = f"{repr_str}({k}={v})"
                break
        return return_str

    # Note: this preserves the input type of `self.axis`, so is safe within a
    # single UHI library, but not cross-library. Returns None for the axis if
    # an axis is not provided, the caller should make an axis if that's the
    # case.
    def axis_mapping(
        self, axis: PlottableAxis
    ) -> tuple[Sequence[int], PlottableAxis | None]:
        return (self.group_mapping(axis), self.axis)

    def group_mapping(self, axis: PlottableAxis) -> Sequence[int]:
        """
        Return the list of group sizes (numbers of adjacent bins to merge)
        for ``axis``. For explicit groups, the sum of the group sizes must
        equal the number of bins in the axis. For a factor, this returns
        ``len(axis) // factor`` groups of size ``factor``; if the factor does
        not divide the number of bins evenly, the leftover bins are not part
        of any group (a consumer should merge them into the overflow bin,
        matching the C++ factor-based rebinning).
        """
        if self.groups is not None:
            if sum(self.groups) != len(axis):
                msg = f"The sum of the groups ({sum(self.groups)}) must be equal to the number of bins in the axis ({len(axis)})"
                raise ValueError(msg)
            return self.groups
        if self.factor is not None:
            return [self.factor] * (len(axis) // self.factor)
        if self.edges is not None or self.axis is not None:
            newedges = None
            if self.edges is not None:
                newedges = self.edges
            elif self.axis is not None and hasattr(self.axis, "edges"):
                newedges = self.axis.edges

            if newedges is not None and hasattr(axis, "edges"):
                oldedges = axis.edges
                if not _matches_rebin_endpoint(newedges[0], oldedges):
                    msg = "Edges must start at first bin"
                    raise ValueError(msg)
                if not _matches_rebin_endpoint(newedges[-1], oldedges[::-1]):
                    msg = "Edges must end at last bin"
                    raise ValueError(msg)
                matched_ixes = [np.abs(oldedges - edge).argmin() for edge in newedges]
                missing_edges = [
                    edge
                    for ix, edge in zip(matched_ixes, newedges, strict=False)
                    if not np.isclose(oldedges[ix], edge)
                ]
                if missing_edges:
                    missing_edges_repr = ", ".join(map(str, missing_edges))
                    msg = f"Edge(s) {missing_edges_repr} not found in axis"
                    raise ValueError(msg)
                groups = [
                    int(ix - matched_ixes[i]) for i, ix in enumerate(matched_ixes[1:])
                ]
                if any(size < 1 for size in groups):
                    msg = "Each requested bin must contain at least one source bin"
                    raise ValueError(msg)
                return groups
        raise ValueError("No rebinning factor or groups provided")
