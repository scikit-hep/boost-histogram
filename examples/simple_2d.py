#!/usr/bin/env python3

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

import boost_histogram as bh

# Create 2d-histogram with two axes with 20 equidistant bins from -3 to 3
h = bh.Histogram(
    bh.axis.Regular(20, -3, 3, metadata="x"), bh.axis.Regular(20, -3, 3, metadata="y")
)

# Generate some NumPy arrays with data to fill into histogram,
# in this case normal distributed random numbers in x and y
x_data = np.random.randn(1_000)
y_data = 0.5 * np.random.randn(1_000)

# Fill histogram with NumPy arrays, this is very fast
h.fill(x_data, y_data)

# Get the counts and bin edges in the same order as np.histogram2d.
# For just the counts, h.view() gives a view without copying; the edges
# are available separately as h.axes[0].edges and h.axes[1].edges.
counts, x_edges, y_edges = h.to_numpy()

# pcolormesh expects rows to correspond to y and columns to x.
fig, ax = plt.subplots()
ax.pcolormesh(x_edges, y_edges, counts.T)
ax.set_xlabel(h.axes[0].metadata)
ax.set_ylabel(h.axes[1].metadata)
ax.set_aspect("equal")
plt.savefig("simple_2d.png")
