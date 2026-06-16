.. _usage-storage:

Storages
========

There are several storages to choose from. To select a storage, pass the
``storage=bh.storage.`` argument when making a histogram.

Simple storages
---------------

These storages hold a single value that keeps track of a count, possibly a
weighted count.

Double
^^^^^^

By default, boost-histogram selects the ``Double()`` storage. For most uses,
this should be ideal. It is just as fast as the ``Int64()`` storage, it can fill
up to 53 bits of information (9 quadrillion) counts per cell, and supports
weighted fills. It can also be scaled by a floating point values without making
a copy.

.. code-block:: python3

    h = bh.Histogram(bh.axis.Regular(10, 0, 1))  # Double() is the default
    h.fill([0.2, 0.3], weight=[0.5, 2])  # Weights are optional
    print(f"{h[bh.loc(.2)]=}\n{h[bh.loc(.3)]=}")

.. code-block:: text

    h[bh.loc(.2)]=0.5
    h[bh.loc(.3)]=2.0

Unlimited
^^^^^^^^^

The Unlimited storage starts as an 8-bit integer and grows, and converts to a
double if weights are used (or, currently, if a view is requested). This allows
you to keep the memory usage minimal, at the expense of occasionally making an
internal copy.

Int64
^^^^^

A true integer storage is provided, as well; this storage has the ``np.uint64``
datatype.  This eventually should provide type safety by not accepting
non-integer fills for data that should represent raw, unweighted counts.

.. code-block:: python3

    h = bh.Histogram(bh.axis.Regular(10, 0, 1), storage=bh.storage.Int64())
    h.fill([0.2, 0.3], weight=[1, 2])  # Integer weights supported
    print(f"{h[bh.loc(.2)]=}\n{h[bh.loc(.2)]=}")

.. code-block:: text

    h[bh.loc(.2)]=1
    h[bh.loc(.3)]=2


AtomicInt64
^^^^^^^^^^^

This storage is like ``Int64()``, but also provides a thread safety guarantee.
You can fill a single histogram from multiple threads.


Sparse storages
---------------

Each sparse storage has a dense equivalent with the same cell type, but only the
bins that are actually filled are stored (in a hash map keyed on the bin index).
This makes histograms over very large or high-dimensional axis spaces feasible,
where a dense grid would not fit in memory even though only a small fraction of
the bins are ever filled.

=========================  ====================
Sparse storage             Dense equivalent
=========================  ====================
``DoubleSparse()``         ``Double()``
``Int64Sparse()``          ``Int64()``
``WeightSparse()``         ``Weight()``
``MeanSparse()``           ``Mean()``
``WeightedMeanSparse()``   ``WeightedMean()``
=========================  ====================

The examples use ``DoubleSparse``; the others behave the same way. The operators
follow the dense equivalent. For example, the accumulator storages do not
support ``h1 - h2``, and ``Int64Sparse`` becomes ``DoubleSparse`` when you
multiply or divide it by a float.
:meth:`~boost_histogram.Histogram.to_coo` returns the cells of an accumulator
storage as a record view (such as :class:`~boost_histogram.view.WeightedSumView`).

.. code-block:: python3

    import boost_histogram as bh

    # A 5-dimensional grid; dense storage would need 10**15 cells.
    axes = [bh.axis.Regular(1000, 0, 1) for _ in range(5)]
    h = bh.Histogram(*axes, storage=bh.storage.DoubleSparse())
    h.fill(*data)  # only the filled cells are allocated

Because the data is not stored as a dense array, **sparse storage is not a
drop-in replacement for a dense histogram**. Operations that can be expressed
without materializing the full grid keep the result sparse; operations that need
a dense buffer raise a clear ``TypeError`` (pointing you at
:meth:`~boost_histogram.Histogram.to_coo`) rather than silently densifying.

Stays sparse (or returns a scalar):

* Reading a single bin: ``h[bh.loc(...)]``, ``h[5]``.
* Picking a bin on some axes and slicing the others: ``h[2, :]``,
  ``h[bh.loc("a"), 10:60]``.
* Integer slicing (``h[10:60]``), rebinning (``h[:: bh.rebin(2)]``), integration
  (``h[10:60:sum]``), and projection (``h.project(0)``).
* ``.sum()``, ``.empty()``, and ``==`` comparison -- these iterate only the
  filled cells, never the dense grid.
* Adding and subtracting two histograms (``h1 + h2``, ``h1 - h2`` where the
  dense equivalent supports it) -- only the
  filled cells are merged, and differing growable axes are merged like they are
  for dense storage. Scalar ``*`` / ``/`` scale only the filled cells, so ``0``
  stays ``0``. A scalar that does not keep an empty cell at zero (``h / 0``,
  ``h * np.inf``, ``h * np.nan``) raises ``ValueError``.
* ``copy``/``deepcopy``, pickling, and UHI serialization. ``to_uhi`` writes the
  standard UHI sparse form (an ``index`` array next to the value arrays), and
  ``from_uhi`` reads that form into the matching sparse storage.

Densifies into a fresh array (works, but allocates the full dense shape):

* The copying accessors ``h.values()``, ``h.variances()``, ``h.counts()``. Only
  use these when the dense shape fits in memory; otherwise prefer
  :meth:`~boost_histogram.Histogram.to_coo`. A shape that does not fit raises
  ``MemoryError``.
* The NumPy-style functions (``bh.numpy.histogram`` and the others) without
  ``histogram=``; they return a dense array.

The flattened bin index is the key of a cell, so the total number of bins
(flow bins included) must not be more than the ``intptr_t`` maximum (``2**63 - 1`` on
64-bit platforms). A histogram that is too large, or a growing axis that makes
it too large, raises ``OverflowError``.

.. warning::

   Do not fill one sparse histogram from several threads at the same time, or
   read it during a fill in another thread. A fill can reallocate the hash map,
   so this can crash the interpreter. Use ``h.fill(..., threads=N)``, which is
   safe (not available for the mean storages), or fill one histogram in each
   thread and add them.

Unsupported -- raises ``TypeError``:

* ``h.view()`` and ``np.asarray(h)`` -- there is no contiguous buffer to view.
* Writes: ``h[...] = value`` (filling with ``h.fill(...)`` is the only write path).
* Scalar ``+`` / ``-`` -- these would add to *every* cell, filling the grid.
* A scalar divided by a histogram (``2 / h``) -- the empty cells would become
  infinite.
* Cell-wise ``*`` / ``/`` between two histograms -- division would fill every
  cell (``0 / 0`` is NaN), so both are refused.
* Fancy indexing that gathers through a dense view: categorical list picks
  (``h[:, [0, 2]]``) and NumPy array indexing (``h[np.array([...])]``).
* Rebinning with groups (``bh.rebin(groups=[...])``); an integer factor works.

Reading the filled cells
^^^^^^^^^^^^^^^^^^^^^^^^

:meth:`~boost_histogram.Histogram.to_coo` returns the filled cells in coordinate
(COO) form -- a tuple of per-axis index arrays (in the style of
:func:`numpy.nonzero`, so they can be used directly as a fancy index) and the
array of corresponding values:

.. code-block:: python3

    h = bh.Histogram(bh.axis.Regular(5, 0, 5), storage=bh.storage.DoubleSparse())
    h.fill([1.5, 1.5, 3.5])

    indices, values = h.to_coo()
    # indices == (array([1, 3]),)   values == array([2., 1.])

Pass ``flow=True`` to include the underflow/overflow bins (the indices then run
over the with-flow grid, with underflow at ``0``).

The cells come in the order of the hash map, which is not stable. Pass
``sort=True`` to get the order of :func:`numpy.nonzero`, where the first axis
changes slowest.

:meth:`~boost_histogram.Histogram.to_coo` also works on dense storage, so the
same code can read both kinds. There it returns the cells that are not zero (for
an accumulator storage, the cells where any field is not zero), always sorted.

Converting to a dense histogram
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

To get a dense histogram, make one with the same axes and the dense equivalent
storage, then copy the filled cells into its view:

.. code-block:: python3

    dense = bh.Histogram(*h.axes, storage=bh.storage.Double())
    indices, values = h.to_coo(flow=True)
    dense.view(flow=True)[indices] = values

This works for all sparse storages. For an accumulator storage, ``values`` is a
record view, so all the fields of each cell are copied.

Converting to a SciPy sparse array
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For a 2D histogram, the COO output maps directly onto a
:class:`scipy.sparse.coo_array`. The per-axis index arrays are the row and
column coordinates, and ``h.axes.size`` is the dense shape:

.. code-block:: python3

    from scipy.sparse import coo_array

    h = bh.Histogram(
        bh.axis.Regular(1000, 0, 1000),
        bh.axis.Regular(1000, 0, 1000),
        storage=bh.storage.DoubleSparse(),
    )
    h.fill(xs, ys)

    (rows, cols), values = h.to_coo()
    matrix = coo_array((values, (rows, cols)), shape=h.axes.size)

(SciPy sparse arrays are two-dimensional, so this applies to 2D histograms; for
higher dimensions, use the ``(indices, values)`` pair directly, e.g. with an
N-dimensional sparse library such as ``sparse``.)


Accumulator storages
--------------------

These storages hold more than one number internally. They return a smart view when queried
with ``.view()``; see :ref:`usage-accumulators` for information on each accumulator and view.

Weight
^^^^^^

This storage keeps a sum of weights as well (in CERN ROOT, this is like calling
``.Sumw2()`` before filling a histogram). It uses the ``WeightedSum`` accumulator.

MultiCell
^^^^^^^^^

This storage is like the ``Double`` storage but supports storing multiple entries per bin independently. This is useful if one has to deal with many independent weights per event that all correspond to the same parameter (they will a be binned into the same bin) and have to be summed independently (e.g. to track the effect of systematic variations). It is supposed to be filled much faster compared to filling many histograms with a ``Weight`` storage type in a loop if one deals with a large number of different weights.

The number of entries per bin has to be fixed and is provided to the storage at its construction through

.. code-block:: python3

    bh.Histogram(…, storage=MultiCell(nelem))

where ``nelem`` is the number of entries per bin.
The entries have to provided as a 2-dimensional array ``(n, nelem)`` with the first dimension being the events to histogram and the second axis being the entries per event.
To fill a histogram ``h`` one has to provide the entries via the ``weight`` keyword:

.. code-block:: python3

    h.fill(..., weight=weights)

Any slicing or projection operation works for ``MultiCell`` histograms identical to any other histogram with different storage type, the entries are here not considered an additional axis for the histogram.
Calling ``h.view()`` returns an array where the entries are indexed as the first axis (e.g. ``h.view()[0]`` is the histogram content for the first entry per bin).
Contrary to the ``Weight`` storage the ``MultiCell`` storage does not track variances (it does not track the sum of weights squared) because this might not be necessary for every entry index. Instead, the user is supposed to track the variances themselves if required. This could be achieved by providing the variances as a separate entry to the ``MultiCell`` histogram by increasing the number of entries that are stored per bin (e.g. one could provide the square of ``weights[:, 0]`` as ``weights[:, 1]`` to track the sum of weight squared of the first entry index in the second entry index).
Note: If you should ever need to use the lowlevel ``h._hist.fill()`` function with a ``MultiCell`` storage you will have to use the ``sample`` keyword to pass the weights instead of the ``weight`` keyword because that is used on the C++ side, but the highlevel python boost_histogram API hides this from the user.


Collector
^^^^^^^^^

This storage keeps the *original* sample values that fall into each bin, instead of aggregating them. Every bin holds a variable-length list of values, so the storage is unbounded in memory. It is filled by providing the values to collect through the ``sample`` keyword:

.. code-block:: python3

    h = bh.Histogram(bh.axis.Regular(10, 0, 1), storage=bh.storage.Collector())
    h.fill(x, sample=values)

Each value in ``sample`` is appended to the bin selected by the corresponding coordinate in ``x``. Because the per-bin data is ragged, ``h.view()`` returns a NumPy object-dtype array with the same shape as the histogram axes, where each element is a 1-D ``float64`` array of that bin's collected values (a copy). Indexing a single bin (``h[i]``), like ``h.sum()``, returns that bin's cell as a :class:`~boost_histogram.accumulators.Values` accumulator: a sequence of the collected floats (``len``, indexing, and iteration work) whose ``.value`` attribute gives them as a NumPy array.

Adding two collector histograms, ``project``, and slicing/cropping ``reduce`` (including factor rebinning) all concatenate the collected values. Because the view returns copies rather than a live buffer, the operations that write back through the view are not supported for this storage and raise ``NotImplementedError``: item assignment (``h[...] = ...``), arithmetic with arrays or scalars (e.g. ``h * 2``), group-based rebinning, integer picking on a subset of axes, and list-based selection. Weighted and threaded filling are also unsupported.


WeightedCollector
^^^^^^^^^^^^^^^^^

This is the weighted analog of ``Collector``: it keeps the original ``(value, weight)`` pairs that fall into each bin. It is filled like ``WeightedMean``, with a required ``sample`` and an optional ``weight`` (a scalar weight broadcasts; an omitted weight is stored as ``1.0``):

.. code-block:: python3

    h = bh.Histogram(bh.axis.Regular(10, 0, 1), storage=bh.storage.WeightedCollector())
    h.fill(x, sample=values, weight=weights)

``h.view()`` returns a NumPy object-dtype array where each element is a 1-D structured array with ``value`` and ``weight`` fields (a copy), so ``h.view()[i]["value"]`` and ``h.view()[i]["weight"]`` give that bin's collected samples and weights. Indexing a single bin (``h[i]``), like ``h.sum()``, returns the cell as a :class:`~boost_histogram.accumulators.WeightedValues` accumulator: a sequence of ``(value, weight)`` tuples (``len``, indexing, and iteration work) with ``.value`` and ``.weight`` attributes giving the two columns as NumPy arrays.

The supported and unsupported operations are the same as for ``Collector``, except that weighted filling is, of course, supported.


Mean
^^^^

This storage tracks a "Profile", that is, the mean value of the accumulation instead of the sum.
It stores the count (as a double), the mean, and a term that is used to compute the variance. When
filling, you must add a ``sample=`` term.


WeightedMean
^^^^^^^^^^^^

This is similar to Mean, but also keeps track a sum of weights like term as well.
