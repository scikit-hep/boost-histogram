from __future__ import annotations

__lazy_modules__ = {f"{__spec__.parent}.typing"}

from ._core.accumulators import (  # pylint: disable=import-error,no-name-in-module
    Mean,
    Sum,
    Values,
    WeightedMean,
    WeightedSum,
    WeightedValues,
)
from .typing import Accumulator

__all__ = (
    "Accumulator",
    "Mean",
    "Sum",
    "Values",
    "WeightedMean",
    "WeightedSum",
    "WeightedValues",
)

for cls in (Sum, Mean, WeightedSum, WeightedMean, Values, WeightedValues):
    cls.__module__ = "boost_histogram.accumulators"
del cls
