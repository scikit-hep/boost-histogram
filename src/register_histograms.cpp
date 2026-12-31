// Copyright 2018-2019 Henry Schreiner and Hans Dembinski
//
// Distributed under the 3-Clause BSD License.  See accompanying
// file LICENSE or https://github.com/scikit-hep/boost-histogram for details.

#include <bh_python/pybind11.hpp>

#include <bh_python/axis.hpp>
#include <bh_python/histogram.hpp>
#include <bh_python/make_pickle.hpp>
#include <bh_python/register_histogram.hpp>
#include <bh_python/storage.hpp>
#include <boost/histogram/storage_adaptor.hpp>
#include <boost/histogram/unsafe_access.hpp>

#include <algorithm>

namespace {
// Protocol 5 lets NumPy expose a contiguous array as a PickleBuffer. Keep
// the existing pickle layout, but avoid copying the bins into that array.
template <class S>
py::object reduce_dense(const py::object& self, int protocol) {
    using H          = bh::histogram<vector_axis_variant, S>;
    auto& h          = self.cast<H&>();
    const auto& axes = bh::unsafe_access::axes(h);
    // A growing fill can invalidate the buffer even while self is alive.
    if(protocol < 5
       || std::any_of(
           axes.begin(),
           axes.end(),
           [](const auto& ax) { return ax.options() & bh::axis::option::growth; })) {
        return py::module_::import("builtins")
            .attr("object")
            .attr("__reduce_ex__")(self, protocol);
    }

    py::list state;
    tuple_oarchive oa{state, bh::unsafe_access::storage(h).data(), self};
    oa << h;
    return py::make_tuple(py::module_::import("copyreg").attr("__newobj__"),
                          py::make_tuple(py::type::of(self)),
                          py::tuple(state),
                          py::none(),
                          py::none());
}
} // namespace

// NOLINTNEXTLINE(misc-use-internal-linkage)
void register_histograms(py::module& hist) {
    hist.attr("_axes_limit") = BOOST_HISTOGRAM_DETAIL_AXES_LIMIT;

    register_histogram<storage::int64>(
        hist,
        "any_int64",
        "N-dimensional histogram for unlimited size data with any axis types.")
        .def("__reduce_ex__", &reduce_dense<storage::int64>);

    register_histogram<storage::unlimited>(
        hist,
        "any_unlimited",
        "N-dimensional histogram for unlimited size data with any axis types.");

    register_histogram<storage::double_>(
        hist,
        "any_double",
        "N-dimensional histogram for real-valued data with weights with any axis "
        "types.")
        .def("__reduce_ex__", &reduce_dense<storage::double_>);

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
}
