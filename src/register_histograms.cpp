// Copyright 2018-2019 Henry Schreiner and Hans Dembinski
//
// Distributed under the 3-Clause BSD License.  See accompanying
// file LICENSE or https://github.com/scikit-hep/boost-histogram for details.

#include <bh_python/pybind11.hpp>

#include <bh_python/axis.hpp>
#include <bh_python/histogram.hpp>
#include <bh_python/register_histogram.hpp>
#include <bh_python/storage.hpp>
#include <boost/histogram/storage_adaptor.hpp>

// NOLINTNEXTLINE(misc-use-internal-linkage)
void register_histograms(py::module& hist) {
    hist.attr("_axes_limit") = BOOST_HISTOGRAM_DETAIL_AXES_LIMIT;

    // Make the weighted collector's per-bin entries visible to numpy as a
    // structured dtype; used by view() (the macro cannot take template commas)
    using weighted_collector_entry = accumulators::weighted_collector<double>::entry;
    PYBIND11_NUMPY_DTYPE(weighted_collector_entry, value, weight);

    register_histogram<storage::int64>(
        hist,
        "any_int64",
        "N-dimensional histogram for unlimited size data with any axis types.");

    register_histogram<storage::unlimited>(
        hist,
        "any_unlimited",
        "N-dimensional histogram for unlimited size data with any axis types.");

    register_histogram<storage::double_>(
        hist,
        "any_double",
        "N-dimensional histogram for real-valued data with weights with any axis "
        "types.");

    register_histogram<storage::atomic_int64>(
        hist,
        "any_atomic_int64",
        "N-dimensional histogram for threadsafe integer data with any axis types.");

    register_histogram<storage::weight>(
        hist,
        "any_weight",
        "N-dimensional histogram for weighted data with any axis types.");

    register_histogram<storage::mean>(
        hist,
        "any_mean",
        "N-dimensional histogram for sampled data with any axis types.");

    register_histogram<storage::weighted_mean>(
        hist,
        "any_weighted_mean",
        "N-dimensional histogram for weighted and sampled data with any axis types.");

    register_histogram<storage::multi_cell>(
        hist,
        "any_multi_cell",
        "N-dimensional histogram for storing multiple cells at once with any axis "
        "types.");

    register_histogram<storage::double_sparse>(
        hist,
        "any_double_sparse",
        "N-dimensional histogram for real-valued data using sparse storage (only "
        "filled cells are stored) with any axis types.");

    register_histogram<storage::int64_sparse>(
        hist,
        "any_int64_sparse",
        "N-dimensional histogram for integer data using sparse storage with any axis "
        "types.");

    register_histogram<storage::weight_sparse>(
        hist,
        "any_weight_sparse",
        "N-dimensional histogram for weighted data using sparse storage with any axis "
        "types.");

    register_histogram<storage::mean_sparse>(
        hist,
        "any_mean_sparse",
        "N-dimensional histogram for sampled data using sparse storage with any axis "
        "types.");

    register_histogram<storage::weighted_mean_sparse>(
        hist,
        "any_weighted_mean_sparse",
        "N-dimensional histogram for weighted and sampled data using sparse storage "
        "with any axis types.");

    register_histogram<storage::collector>(
        hist,
        "any_collector",
        "N-dimensional histogram that collects the original sample values in each bin "
        "with any axis types.");

    register_histogram<storage::weighted_collector>(
        hist,
        "any_weighted_collector",
        "N-dimensional histogram that collects the original (sample, weight) pairs in "
        "each bin with any axis types.");
}
