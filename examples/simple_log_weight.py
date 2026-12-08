#!/usr/bin/env python3

from __future__ import annotations

import boost_histogram as bh

# make 1-d histogram with 5 logarithmic bins from 1e0 to 1e5
h = bh.Histogram(
    bh.axis.Regular(5, 1e0, 1e5, metadata="x", transform=bh.axis.transform.log),
    storage=bh.storage.Weight(),
)

# Each bin receives four entries of weight 2: the sum of weights is 8,
# and the standard deviation is sqrt(4 * 2**2) = 4.
x = (2e0, 2e1, 2e2, 2e3, 2e4)
for _ in range(4):
    h.fill(x, weight=2)

# iterate over bins and access bin counter
for idx, (lower, upper) in enumerate(h.axes[0]):
    val = h[idx]
    print(f"bin {idx} [{lower:g}, {upper:g}): {val.value} +/- {val.variance**0.5}")

# under- and overflow bin
lo, up = h.axes[0][bh.underflow]
print(
    f"underflow [{lo:g}, {up:g}): {h[bh.underflow].value} +/- {h[bh.underflow].variance ** 0.5}"
)
lo, up = h.axes[0][bh.overflow]
print(
    f"overflow  [{lo:g}, {up:g}): {h[bh.overflow].value} +/- {h[bh.overflow].variance ** 0.5}"
)
