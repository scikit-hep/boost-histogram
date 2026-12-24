// Copyright 2018-2019 Henry Schreiner and Hans Dembinski
//
// Distributed under the 3-Clause BSD License.  See accompanying
// file LICENSE or https://github.com/scikit-hep/boost-histogram for details.

#pragma once

#include <bh_python/pybind11.hpp>

#include <bh_python/accumulators/mean.hpp>
#include <bh_python/accumulators/weighted_mean.hpp>
#include <bh_python/accumulators/weighted_sum.hpp>
#include <bh_python/axis.hpp>
#include <bh_python/multi_cell.hpp>
#include <bh_python/storage.hpp>

#include <boost/histogram/algorithm/empty.hpp>
#include <boost/histogram/algorithm/project.hpp>
#include <boost/histogram/algorithm/reduce.hpp>
#include <boost/histogram/algorithm/sum.hpp>
#include <boost/histogram/detail/axes.hpp>
#include <boost/histogram/detail/index_translator.hpp>
#include <boost/histogram/detail/static_if.hpp>
#include <boost/histogram/histogram.hpp>
#include <boost/histogram/indexed.hpp>
#include <boost/histogram/unsafe_access.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace pybind11 {

/// The descriptor for atomic_* is the same as the descriptor for *, as long this uses
/// standard layout
template <class T>
struct format_descriptor<bh::accumulators::count<T, true>> : format_descriptor<T> {
    static_assert(std::is_standard_layout<bh::accumulators::count<T, true>>::value, "");
};

} // namespace pybind11

namespace detail {

template <class Axes, class T>
py::buffer_info make_buffer_impl(const Axes& axes, bool flow, T* ptr) {
    // strides are in bytes
    auto shape         = bh::detail::make_stack_buffer<py::ssize_t>(axes);
    auto strides       = bh::detail::make_stack_buffer<py::ssize_t>(axes);
    py::ssize_t stride = sizeof(T);
    unsigned rank      = 0;
    char* start        = reinterpret_cast<char*>(ptr);
    bh::detail::for_each_axis(axes, [&](const auto& axis) {
        const bool underflow
            = bh::axis::traits::options(axis) & bh::axis::option::underflow;
        if(!flow && underflow)
            start += stride;
        const auto extent = bh::axis::traits::extent(axis);
        shape[rank]       = flow ? extent : axis.size();
        strides[rank]     = stride;
        stride *= extent;
        ++rank;
    });

    return py::buffer_info(
        start,                              // Pointer to buffer
        sizeof(T),                          // Size of one scalar
        py::format_descriptor<T>::format(), // Python format descriptor
        static_cast<py::ssize_t>(rank),     // Number of dimensions
        shape,                              // Buffer shape
        strides                             // Strides (in bytes) for each index
    );
}

struct double_converter {
    template <class T, class Buffer>
    void operator()(T* tp, Buffer& b) const {
        b.template make<double>(b.size, tp);
    }

    template <class Buffer>
    void operator()(double*, Buffer&) const {} // nothing to do
};
} // namespace detail

/// Build and return a buffer over the current data.
/// Flow controls whether under/over flow bins are present
template <class A, class T>
py::buffer_info make_buffer(bh::histogram<A, bh::dense_storage<T>>& h, bool flow) {
    const auto& axes = bh::unsafe_access::axes(h);
    auto& storage    = bh::unsafe_access::storage(h);
    return detail::make_buffer_impl(axes, flow, storage.data());
}

/// Sparse storage keeps only filled cells in a hash map, so there is no
/// contiguous buffer to expose. Callers should use ``to_coo()`` instead. We
/// throw rather than return an empty buffer so ``.view()`` / ``np.asarray`` give
/// a single, clear error.
template <class A, class T>
py::buffer_info make_buffer(bh::histogram<A, storage::sparse_storage<T>>& /* h */,
                            bool /* flow */) {
    throw py::type_error(
        "sparse storage does not support .view() or buffer access; use .to_coo()");
}

/// Specialization for unlimited_buffer
template <class A, class Allocator>
py::buffer_info make_buffer(bh::histogram<A, bh::unlimited_storage<Allocator>>& h,
                            bool flow) {
    const auto& axes = bh::unsafe_access::axes(h);
    auto& storage    = bh::unsafe_access::storage(h);
    // User requested a view into the memory of unlimited storage. We convert
    // the internal storage to double now to avoid the view becoming invalid
    // upon changes to the histogram. This is the only way to provide a safe
    // view, because we cannot automatically update the view when the
    // underlying memory buffer changes. In practice it is ok, because users
    // usually want to get the view after filling the histogram, and then the
    // counts are usually converted to doubles for further processing anyway.
    auto& buffer = bh::unsafe_access::unlimited_storage_buffer(storage);
    buffer.visit(detail::double_converter(), buffer);
    return detail::make_buffer_impl(axes, flow, static_cast<double*>(buffer.ptr));
}

/// From C++17
template <class T>
constexpr std::add_const_t<T>& std_as_const(T& t) noexcept {
    return t;
}

/// Specialization for multi_cell buffer
template <class A, class T>
py::buffer_info make_buffer(bh::histogram<A, bh::multi_cell<T>>& h, bool flow) {
    const auto& axes = bh::unsafe_access::axes(h);
    auto& storage    = bh::unsafe_access::storage(h);
    using AxesVec    = std::decay_t<decltype(axes)>;
    AxesVec new_axes;
    // Add the cells as a first pseudo-axis to treat them correctly for the buffer
    // creation. This will create a buffer in the shape (nelem, axis_1, axis_2, ...)
    // where nelem is the number of cells per bin This also coincides with how the
    // cells are stored on the multi cell storage side Having the cells as the
    // last dimension might feel more natural, but does not work with the current
    // storage implementation
    new_axes.emplace_back(axis::integer_none{0, static_cast<int>(storage.nelem())});
    new_axes.insert(std::end(new_axes), std::begin(axes), std::end(axes));
    return detail::make_buffer_impl(
        std_as_const(new_axes), flow, static_cast<double*>(storage.get_buffer()));
}

/// Trait identifying our sparse (hash-map backed) storages.
template <class S>
struct is_sparse_storage : std::false_type {};

template <class T>
struct is_sparse_storage<storage::sparse_storage<T>> : std::true_type {};

namespace detail {
/// Per-axis layout used to (un)ravel a flat sparse storage index. The flat index
/// counts flow bins, with underflow (when present) at position 0, exactly like
/// make_buffer_impl above.
struct axis_layout {
    std::size_t extent;    // size + has_underflow + has_overflow
    std::size_t size;      // number of normal (in-range) bins
    std::size_t underflow; // 1 if this axis has an underflow bin, else 0
};

/// Throws if a flat key cannot address every cell of the grid. Boost's own
/// check misses a product that wraps more than once; two bins then share a key.
/// Boost computes linear indices as intptr_t, so the limit is its maximum.
template <class Axes>
std::vector<axis_layout> make_axis_layout(const Axes& axes) {
    std::vector<axis_layout> layout;
    std::size_t cells = 1;
    bh::detail::for_each_axis(axes, [&layout, &cells](const auto& ax) {
        const bool has_underflow
            = bh::axis::traits::options(ax) & bh::axis::option::underflow;
        const auto extent = static_cast<std::size_t>(bh::axis::traits::extent(ax));
        constexpr auto max_cells
            = static_cast<std::size_t>(std::numeric_limits<std::intptr_t>::max());
        if(extent != 0 && cells > max_cells / extent)
            throw std::overflow_error(
                "sparse storage cannot index this many bins on this platform");
        cells *= extent;
        layout.push_back({extent,
                          static_cast<std::size_t>(ax.size()),
                          has_underflow ? std::size_t{1} : std::size_t{0}});
    });
    return layout;
}

template <class Axes>
void check_sparse_grid(const Axes& axes, std::true_type /* sparse */) {
    make_axis_layout(axes);
}

template <class Axes>
void check_sparse_grid(const Axes& /* axes */, std::false_type /* sparse */) {}

/// Sparse replacement for bh::detail::storage_grower::apply, which visits
/// every logical cell. Only the stored keys move to the grown grid.
template <class Grower, class T>
void grow_sparse(const Grower& grower,
                 storage::sparse_storage<T>& s,
                 const bh::axis::index_type* shifts) {
    using map_type = ::storage::sparse_map<T>;

    // Throws before the storage changes if the grown grid is too large.
    const auto layout = make_axis_layout(grower.axes_);
    const auto rank   = layout.size();
    auto& map         = static_cast<map_type&>(s);

    map_type grown;
    grown.reserve(map.size());

    for(const auto& kv : map) {
        std::size_t lin    = kv.first;
        std::size_t out    = 0;
        std::size_t stride = 1;
        for(std::size_t ax = 0; ax < rank; ++ax) {
            const auto& info = layout[ax];
            const auto old_extent
                = static_cast<std::size_t>(grower.data_[ax].old_extent);
            const std::size_t idx = lin % old_extent;
            lin /= old_extent;

            const bool has_overflow = info.extent > info.underflow + info.size;
            std::size_t pos         = 0;
            if(info.underflow != 0 && idx == 0)
                pos = 0;
            else if(has_overflow && idx == old_extent - 1)
                pos = info.extent - 1;
            else
                pos = idx + static_cast<std::size_t>(shifts[ax] > 0 ? shifts[ax] : 0);
            out += pos * stride;
            stride *= info.extent;
        }
        grown.emplace(out, kv.second);
    }

    s.reset(grower.new_size_);
    map = std::move(grown);
}

/// True if a flat sparse storage key addresses an in-range (non-flow) cell.
inline bool is_inner_cell(std::size_t lin, const std::vector<axis_layout>& layout) {
    for(const auto& info : layout) {
        const std::size_t iflow = lin % info.extent;
        lin /= info.extent;
        if(iflow < info.underflow || iflow >= info.underflow + info.size)
            return false;
    }
    return true;
}

/// Unravel a flat sparse key into boost's signed per-axis indices (underflow at
/// -1, overflow at size), the index space bh::histogram::at() expects. Returns
/// true for an in-range (non-flow) cell.
inline bool unravel_signed(std::size_t lin,
                           const std::vector<axis_layout>& layout,
                           std::vector<bh::axis::index_type>& out) {
    bool inner = true;
    for(std::size_t ax = 0; ax < layout.size(); ++ax) {
        const auto& info = layout[ax];
        out[ax]          = static_cast<bh::axis::index_type>(lin % info.extent)
                           - static_cast<bh::axis::index_type>(info.underflow);
        inner = inner && out[ax] >= 0 && static_cast<std::size_t>(out[ax]) < info.size;
        lin /= info.extent;
    }
    return inner;
}

/// Inverse of unravel_signed.
inline std::size_t ravel_signed(const std::vector<bh::axis::index_type>& idx,
                                const std::vector<axis_layout>& layout) {
    std::size_t lin    = 0;
    std::size_t stride = 1;
    for(std::size_t ax = 0; ax < layout.size(); ++ax) {
        const auto& info = layout[ax];
        lin += static_cast<std::size_t>(
                   idx[ax] + static_cast<bh::axis::index_type>(info.underflow))
               * stride;
        stride *= info.extent;
    }
    return lin;
}

template <class T>
struct is_mean : std::false_type {};
template <class T>
struct is_mean<accumulators::mean<T>> : std::true_type {};
template <class T>
struct is_mean<accumulators::weighted_mean<T>> : std::true_type {};

template <class T>
const T& mean_weight(const accumulators::mean<T>& m) {
    return m.count;
}

template <class T>
const T& mean_weight(const accumulators::weighted_mean<T>& m) {
    return m.sum_of_weights;
}

/// First pass of merge_cells: `value` of dst holds the weighted sum of the means.
template <class T>
void add_mean_weights(accumulators::mean<T>& dst, const accumulators::mean<T>& src) {
    dst.count += src.count;
    dst.value += src.count * src.value;
}

template <class T>
void add_mean_weights(accumulators::weighted_mean<T>& dst,
                      const accumulators::weighted_mean<T>& src) {
    dst.sum_of_weights += src.sum_of_weights;
    dst.sum_of_weights_squared += src.sum_of_weights_squared;
    dst.value += src.sum_of_weights * src.value;
}

/// Second pass of merge_cells: `value` of dst is the final mean.
template <class T>
void add_mean_deltas(accumulators::mean<T>& dst, const accumulators::mean<T>& src) {
    const auto delta = src.value - dst.value;
    dst._sum_of_deltas_squared
        += src._sum_of_deltas_squared + src.count * delta * delta;
}

template <class T>
void add_mean_deltas(accumulators::weighted_mean<T>& dst,
                     const accumulators::weighted_mean<T>& src) {
    const auto delta = src.value - dst.value;
    dst._sum_of_weighted_deltas_squared
        += src._sum_of_weighted_deltas_squared + src.sum_of_weights * delta * delta;
}

template <class D, class T>
void add_cell(D& dst, const T& src) {
    dst += src;
}

template <class T>
void add_cell(bh::accumulators::sum<double>& dst, const T& src) {
    dst += static_cast<double>(src);
}

template <class Map, class Target, class EachTarget>
void merge_cells(const Map& map,
                 Target&& target,
                 EachTarget&& /* each_target */,
                 std::false_type /* mean */) {
    for(const auto& kv : map)
        if(kv.second != typename Map::mapped_type{})
            if(auto* dst = target(kv.first))
                add_cell(*dst, kv.second);
}

template <class Map, class Target, class EachTarget>
void merge_cells(const Map& map,
                 Target&& target,
                 EachTarget&& each_target,
                 std::true_type /* mean */) {
    // Like operator+=, ignore the cells without weight; their mean can be NaN.
    for(const auto& kv : map)
        if(mean_weight(kv.second) != 0)
            if(auto* dst = target(kv.first))
                add_mean_weights(*dst, kv.second);

    each_target([](auto& cell) {
        // Keep 0 if the weights and the weighted sum are both 0.
        if(cell.value != 0)
            cell.value /= mean_weight(cell);
    });

    for(const auto& kv : map)
        if(mean_weight(kv.second) != 0)
            if(auto* dst = target(kv.first))
                add_mean_deltas(*dst, kv.second);
}

/// Add each filled cell of `map` to the cell that `target(key)` gives; nullptr
/// skips the cell. `each_target(f)` must call f on every target cell.
///
/// operator+= of a mean divides by the running sum of weights. That sum can be
/// zero part way through a merge of many cells when the total is not, and the
/// hash order decides if it is. Thus the means merge in two passes: the
/// weights and the mean, then the deltas from the final mean.
template <class Map, class Target, class EachTarget>
void merge_cells(const Map& map, Target&& target, EachTarget&& each_target) {
    merge_cells(map, target, each_target, is_mean<typename Map::mapped_type>{});
}
} // namespace detail

/// Extract the filled cells of a sparse histogram in COO form. Returns a tuple
/// ``(indices, values)`` where ``indices`` is an ``(ndim, n)`` integer array and
/// ``values`` an ``n``-length array. With ``flow=False`` the flow cells are
/// dropped and indices run 0..size-1; with ``flow=True`` indices run
/// 0..extent-1 (underflow at 0), matching the ``view(flow=True)`` grid.
template <class A, class T>
py::tuple histogram_to_coo(bh::histogram<A, storage::sparse_storage<T>>& h, bool flow) {
    const auto& axes  = bh::unsafe_access::axes(h);
    auto& storage     = bh::unsafe_access::storage(h);
    const auto layout = detail::make_axis_layout(axes);
    const auto rank   = layout.size();

    const auto& map = storage.node_access();

    auto n = static_cast<py::ssize_t>(map.size());
    if(!flow) {
        const py::gil_scoped_release release;
        n = std::count_if(map.begin(), map.end(), [&layout](const auto& kv) {
            return detail::is_inner_cell(kv.first, layout);
        });
    }
    // Only the array allocation needs the GIL.
    py::array_t<py::ssize_t> indices({static_cast<py::ssize_t>(rank), n});
    py::array_t<T> values(n);
    auto ind  = indices.template mutable_unchecked<2>();
    auto* val = values.mutable_data();

    {
        const py::gil_scoped_release release;
        std::vector<bh::axis::index_type> idx(rank);
        py::ssize_t j = 0;
        for(const auto& kv : map) {
            if(!detail::unravel_signed(kv.first, layout, idx) && !flow)
                continue;
            for(std::size_t ax = 0; ax < rank; ++ax)
                ind(static_cast<py::ssize_t>(ax), j)
                    = static_cast<py::ssize_t>(idx[ax])
                      + static_cast<py::ssize_t>(flow ? layout[ax].underflow : 0);
            val[j++] = kv.second;
        }
    }

    return py::make_tuple(std::move(indices), std::move(values));
}

/// Inverse of histogram_to_coo: scatter ``(indices, values)`` back into a sparse
/// histogram. Uses the same flow convention as histogram_to_coo. This is the
/// only bulk write path for sparse storage, since the numpy-buffer based
/// __setitem__ cannot densify the map.
template <class A, class T>
void histogram_from_coo(bh::histogram<A, storage::sparse_storage<T>>& h,
                        const py::array_t<py::ssize_t>& indices,
                        const py::array_t<T>& values,
                        bool flow) {
    const auto& axes  = bh::unsafe_access::axes(h);
    const auto layout = detail::make_axis_layout(axes);
    const auto rank   = layout.size();

    auto ind = indices.template unchecked<2>();
    auto val = values.template unchecked<1>();
    if(static_cast<std::size_t>(ind.shape(0)) != rank)
        throw py::value_error("indices first dimension must equal histogram rank");

    const auto n = val.shape(0);
    if(ind.shape(1) != n)
        throw py::value_error("indices second dimension must match values length");

    // The arrays are read as plain memory from here on.
    const py::gil_scoped_release release;

    // Check before any write, and before a coordinate is narrowed to int.
    for(std::size_t ax = 0; ax < rank; ++ax) {
        const auto limit
            = static_cast<py::ssize_t>(flow ? layout[ax].extent : layout[ax].size);
        for(py::ssize_t j = 0; j < n; ++j) {
            const py::ssize_t coord = ind(static_cast<py::ssize_t>(ax), j);
            if(coord < 0 || coord >= limit)
                throw py::index_error("COO index " + std::to_string(coord)
                                      + " is out of range for axis "
                                      + std::to_string(ax));
        }
    }

    // to_coo gives hash order; without the capacity, that order is superlinear.
    auto& map = static_cast<storage::sparse_map<T>&>(bh::unsafe_access::storage(h));
    map.reserve(std::max(map.size(), static_cast<std::size_t>(n)));

    std::vector<int> at_index(rank);
    for(py::ssize_t j = 0; j < n; ++j) {
        for(std::size_t ax = 0; ax < rank; ++ax) {
            const py::ssize_t coord = ind(static_cast<py::ssize_t>(ax), j);
            // Convert back to boost's at() signed index (underflow -1, overflow size).
            const py::ssize_t signed_idx
                = flow ? coord - static_cast<py::ssize_t>(layout[ax].underflow) : coord;
            at_index[ax] = static_cast<int>(signed_idx);
        }
        h.at(at_index) = val(j);
    }
}

template <class A, class S>
auto histogram_sum(const bh::histogram<A, S>& h, bool flow) {
    return bh::algorithm::sum(h, flow ? bh::coverage::all : bh::coverage::inner);
}

/// The storage iterator of a map-backed histogram visits every *logical* cell
/// (hash lookup per cell), so bh::algorithm::sum would be O(dense size) — for
/// the huge axis spaces sparse storage targets, that never finishes. Sum only
/// the filled cells instead; flow=false unravels each key to skip flow cells.
/// Arithmetic cells use the same compensated double sum as bh::algorithm::sum.
template <class A, class T>
auto histogram_sum(const bh::histogram<A, storage::sparse_storage<T>>& h, bool flow) {
    using arithmetic = std::is_arithmetic<T>;
    using term_t     = std::conditional_t<arithmetic::value, double, T>;
    using sum_t
        = std::conditional_t<arithmetic::value, bh::accumulators::sum<double>, T>;

    const auto& map = bh::unsafe_access::storage(h).node_access();

    // The layout is only necessary to skip the flow cells.
    const auto layout = flow ? std::vector<detail::axis_layout>{}
                             : detail::make_axis_layout(bh::unsafe_access::axes(h));

    sum_t total{};
    detail::merge_cells(
        map,
        [flow, &layout, &total](std::size_t key) {
            return flow || detail::is_inner_cell(key, layout) ? &total : nullptr;
        },
        [&total](auto&& finish) { finish(total); });
    return static_cast<term_t>(total);
}

template <class A, class S>
bool histogram_empty(const bh::histogram<A, S>& h, bool flow) {
    return bh::algorithm::empty(h, flow ? bh::coverage::all : bh::coverage::inner);
}

/// Sparse counterpart of bh::algorithm::empty, iterating only the filled cells
/// (see histogram_sum). Explicit zeros (left behind by e.g. -=) count as empty.
template <class A, class T>
bool histogram_empty(const bh::histogram<A, storage::sparse_storage<T>>& h, bool flow) {
    const auto& map   = bh::unsafe_access::storage(h).node_access();
    const auto layout = flow ? std::vector<detail::axis_layout>{}
                             : detail::make_axis_layout(bh::unsafe_access::axes(h));

    return std::all_of(map.begin(), map.end(), [flow, &layout](const auto& kv) {
        return kv.second == T{} || !(flow || detail::is_inner_cell(kv.first, layout));
    });
}

template <class A, class S>
bool histogram_equal(const bh::histogram<A, S>& a, const bh::histogram<A, S>& b) {
    return a == b;
}

/// Sparse counterpart of histogram::operator==, whose storage comparison walks
/// every logical cell (see histogram_sum). Compare the two maps directly,
/// treating absent keys as zero — the maps are not structurally identical for
/// equal histograms, since -= can leave explicit zeros behind.
template <class A, class T>
bool histogram_equal(const bh::histogram<A, storage::sparse_storage<T>>& a,
                     const bh::histogram<A, storage::sparse_storage<T>>& b) {
    if(!bh::detail::axes_equal(bh::unsafe_access::axes(a), bh::unsafe_access::axes(b)))
        return false;

    const auto& ma = bh::unsafe_access::storage(a).node_access();
    const auto& mb = bh::unsafe_access::storage(b).node_access();

    std::size_t shared = 0;
    for(const auto& kv : ma) {
        const auto it = mb.find(kv.first);
        if(kv.second != (it == mb.end() ? T{} : it->second))
            return false;
        if(it != mb.end())
            ++shared;
    }
    // mb has no key that ma does not have
    if(shared == mb.size())
        return true;
    return std::all_of(mb.begin(), mb.end(), [&ma](const auto& kv) {
        return kv.second == T{} || ma.find(kv.first) != ma.end();
    });
}

namespace detail {

/// Add src's filled cells into dst, translating indices between the (merged)
/// axes like bh::histogram::operator+= does for the whole grid.
template <class Hist>
void add_translated_cells(Hist& dst, const Hist& src) {
    const auto& saxes = bh::unsafe_access::axes(src);
    const auto& smap  = bh::unsafe_access::storage(src).node_access();
    const auto tr
        = bh::detail::make_index_translator(bh::unsafe_access::axes(dst), saxes);
    const auto layout = make_axis_layout(saxes);

    std::vector<bh::axis::index_type> idx(layout.size());
    for(const auto& kv : smap) {
        if(kv.second == typename Hist::value_type{})
            continue;
        unravel_signed(kv.first, layout, idx);
        dst.at(tr(idx)) += kv.second;
    }
}

/// Reserve room in lhs for the cells of rhs that it does not have. Boost merges
/// in the hash order of rhs, which is superlinear if lhs rehashes on the way.
template <class A, class T>
void reserve_for_merge(bh::histogram<A, storage::sparse_storage<T>>& lhs,
                       const bh::histogram<A, storage::sparse_storage<T>>& rhs) {
    auto& lmap = static_cast<storage::sparse_map<T>&>(bh::unsafe_access::storage(lhs));
    const auto& rmap = bh::unsafe_access::storage(rhs).node_access();
    if(lmap.size() + rmap.size() <= lmap.max_load())
        return;
    const auto missing
        = std::count_if(rmap.begin(), rmap.end(), [&lmap](const auto& kv) {
              return lmap.find(kv.first) == lmap.end();
          });
    lmap.reserve(lmap.size() + static_cast<std::size_t>(missing));
}

} // namespace detail

template <class A, class S>
void histogram_iadd(bh::histogram<A, S>& lhs, const bh::histogram<A, S>& rhs) {
    lhs += rhs;
}

/// A collector cell appends with std::vector::insert, which must not be given
/// a range of the same vector. Add a copy when the operands are one histogram.
template <class H>
void collector_iadd(H& lhs, const H& rhs) {
    if(&lhs == &rhs) {
        // NOLINTNEXTLINE(performance-unnecessary-copy-initialization): rhs aliases lhs
        const H copy(rhs);
        lhs += copy;
    } else {
        lhs += rhs;
    }
}

template <class A>
void histogram_iadd(bh::histogram<A, storage::collector>& lhs,
                    const bh::histogram<A, storage::collector>& rhs) {
    collector_iadd(lhs, rhs);
}

template <class A>
void histogram_iadd(bh::histogram<A, storage::weighted_collector>& lhs,
                    const bh::histogram<A, storage::weighted_collector>& rhs) {
    collector_iadd(lhs, rhs);
}

template <class A, class S>
void histogram_isub(bh::histogram<A, S>& lhs, const bh::histogram<A, S>& rhs) {
    lhs -= rhs;
}

template <class A, class T>
void histogram_isub(bh::histogram<A, storage::sparse_storage<T>>& lhs,
                    const bh::histogram<A, storage::sparse_storage<T>>& rhs) {
    if(bh::detail::axes_equal(bh::unsafe_access::axes(lhs),
                              bh::unsafe_access::axes(rhs)))
        detail::reserve_for_merge(lhs, rhs);
    lhs -= rhs;
}

/// Sparse in-place add. Boost only visits filled cells when the axes match,
/// but its growing-axes merge walks the whole grid, so translate only the
/// filled cells there instead.
template <class A, class T>
void histogram_iadd(bh::histogram<A, storage::sparse_storage<T>>& lhs,
                    const bh::histogram<A, storage::sparse_storage<T>>& rhs) {
    const auto& laxes = bh::unsafe_access::axes(lhs);
    const auto& raxes = bh::unsafe_access::axes(rhs);

    if(bh::detail::axes_equal(laxes, raxes)) {
        detail::reserve_for_merge(lhs, rhs);
        lhs += rhs;
        return;
    }

    if(lhs.rank() != rhs.rank())
        throw std::invalid_argument("axes have different length");

    using hist_t = bh::histogram<A, storage::sparse_storage<T>>;
    auto merged
        = hist_t(bh::detail::axes_transform(laxes, raxes, bh::detail::axis_merger{}),
                 storage::sparse_storage<T>());
    detail::check_sparse_grid(bh::unsafe_access::axes(merged), std::true_type{});
    // An upper limit; a merge that keeps the keys also keeps the hash order.
    static_cast<storage::sparse_map<T>&>(bh::unsafe_access::storage(merged))
        .reserve(bh::unsafe_access::storage(lhs).node_access().size()
                 + bh::unsafe_access::storage(rhs).node_access().size());
    detail::add_translated_cells(merged, lhs);
    detail::add_translated_cells(merged, rhs);
    lhs = std::move(merged);
}

template <class A, class S>
auto histogram_reduce(const bh::histogram<A, S>& h,
                      const std::vector<bh::algorithm::reduce_command>& options) {
    return bh::algorithm::reduce(h, options);
}

/// Sparse reduce: the same command normalization and axis construction as
/// bh::algorithm::reduce (the axes lambda is copied from it verbatim), but the
/// cell loop transforms only the filled cells instead of iterating the grid.
template <class A, class T>
auto histogram_reduce(const bh::histogram<A, storage::sparse_storage<T>>& h,
                      const std::vector<bh::algorithm::reduce_command>& options) {
    using bh::axis::index_type;

    const auto& old_axes = bh::unsafe_access::axes(h);
    auto opts
        = bh::detail::make_stack_buffer(old_axes, bh::algorithm::reduce_command{});
    bh::detail::normalize_reduce_commands(opts, options);

    auto axes = bh::detail::axes_transform(
        old_axes, [&opts](std::size_t iaxis, const auto& a_in) {
            using Ax     = std::decay_t<decltype(a_in)>;
            using AO     = bh::axis::traits::get_options<Ax>;
            auto& o      = opts[iaxis];
            o.is_ordered = bh::axis::traits::ordered(a_in);
            if(o.merge > 0) { // option is set?
                o.use_underflow_bin = AO::test(bh::axis::option::underflow);
                o.use_overflow_bin  = AO::test(bh::axis::option::overflow);
                return bh::detail::static_if_c<
                    bh::axis::traits::is_reducible<Ax>::value>(
                    [&o](const auto& a_in) {
                        if(o.range == bh::algorithm::reduce_command::range_t::none) {
                            // no range restriction, pure rebin
                            o.begin.index = 0;
                            o.end.index   = a_in.size();
                        } else {
                            // range restriction, convert values to indices as needed
                            if(o.range
                               == bh::algorithm::reduce_command::range_t::values) {
                                const auto end_value = o.end.value;
                                o.begin.index
                                    = bh::axis::traits::index(a_in, o.begin.value);
                                o.end.index
                                    = bh::axis::traits::index(a_in, o.end.value);
                                // end = index + 1, unless end_value equal to upper
                                // bin edge
                                if(bh::axis::traits::value_as<double>(a_in, o.end.index)
                                   != end_value)
                                    ++o.end.index;
                            }

                            // crop flow bins if index range does not include them
                            if(o.crop) {
                                o.use_underflow_bin &= o.begin.index < 0;
                                o.use_overflow_bin &= o.end.index > a_in.size();
                            }

                            // now limit [begin, end] to [0, size()]
                            if(o.begin.index < 0)
                                o.begin.index = 0;
                            if(o.end.index > a_in.size())
                                o.end.index = a_in.size();
                        }
                        // shorten the index range to a multiple of o.merge;
                        // example [1, 4] with merge = 2 is reduced to [1, 3]
                        o.end.index -= (o.end.index - o.begin.index)
                                       % static_cast<index_type>(o.merge);
                        o.reduced_end = (o.end.index - o.begin.index)
                                        / static_cast<index_type>(o.merge);
                        using Ax2     = std::decay_t<decltype(a_in)>;
                        return Ax2(a_in, o.begin.index, o.end.index, o.merge);
                    },
                    [iaxis](const auto& a_in) {
                        return BOOST_THROW_EXCEPTION(
                                   std::invalid_argument("axis " + std::to_string(iaxis)
                                                         + " is not reducible")),
                               a_in;
                    },
                    a_in);
            }
            // command was not set for this axis; fill noop values and copy
            // original axis
            o.use_underflow_bin = AO::test(bh::axis::option::underflow);
            o.use_overflow_bin  = AO::test(bh::axis::option::overflow);
            o.merge             = 1;
            o.begin.index       = 0;
            o.end.index         = a_in.size();
            o.reduced_end       = a_in.size();
            return a_in;
        });

    auto result = bh::histogram<A, storage::sparse_storage<T>>(
        std::move(axes), storage::sparse_storage<T>());

    using map_type        = ::storage::sparse_map<T>;
    const auto& map       = bh::unsafe_access::storage(h).node_access();
    auto& out_map         = static_cast<map_type&>(bh::unsafe_access::storage(result));
    const auto layout     = detail::make_axis_layout(old_axes);
    const auto out_layout = detail::make_axis_layout(bh::unsafe_access::axes(result));
    const auto rank       = layout.size();

    // Per-cell index transform copied from the bh::algorithm::reduce loop, with
    // the source index j unraveled from the flat key instead of indexed().
    std::vector<index_type> idx(rank);
    const auto target = [&](std::size_t key) -> T* {
        detail::unravel_signed(key, layout, idx);
        bool skip = false;
        auto o    = opts.begin();
        for(std::size_t ax = 0; ax < rank; ++ax, ++o) {
            index_type i = idx[ax] - o->begin.index;
            if(o->is_ordered && i <= -1) {
                i = -1;
                if(!o->use_underflow_bin)
                    skip = true;
            } else {
                if(i >= 0)
                    i /= static_cast<index_type>(o->merge);
                else
                    i = o->reduced_end;
                if(i >= o->reduced_end) {
                    i = o->reduced_end;
                    if(!o->use_overflow_bin)
                        skip = true;
                }
            }
            idx[ax] = i;
        }
        return skip ? nullptr : &out_map[detail::ravel_signed(idx, out_layout)];
    };
    detail::merge_cells(map, target, [&out_map](auto&& finish) {
        for(auto& kv : out_map)
            finish(kv.second);
    });

    return result;
}

template <class A, class S>
auto histogram_project(const bh::histogram<A, S>& h, const std::vector<unsigned>& c) {
    return bh::algorithm::project(h, c);
}

/// Sparse project: same validation and axes as bh::algorithm::project, but sum
/// only the filled cells into the target map (keyed directly in the target's
/// flat flow-layout, so no signed-index round trip is needed).
template <class A, class T>
auto histogram_project(const bh::histogram<A, storage::sparse_storage<T>>& h,
                       const std::vector<unsigned>& c) {
    const auto& old_axes = bh::unsafe_access::axes(h);
    auto axes            = bh::detail::make_empty_dynamic_axes(old_axes);
    axes.reserve(c.size());
    auto seen = bh::detail::make_stack_buffer(old_axes, false);
    for(const auto d : c) {
        if(static_cast<unsigned>(d) >= h.rank())
            throw std::invalid_argument("invalid axis index");
        if(seen[d])
            throw std::invalid_argument("indices are not unique");
        seen[d] = true;
        axes.emplace_back(bh::detail::axis_get(old_axes, d));
    }
    // A zero-extent axis that is dropped can expose a grid past the key range.
    detail::make_axis_layout(axes);

    auto result = bh::histogram<A, storage::sparse_storage<T>>(
        std::move(axes), storage::sparse_storage<T>());

    using map_type    = ::storage::sparse_map<T>;
    const auto& map   = bh::unsafe_access::storage(h).node_access();
    auto& out_map     = static_cast<map_type&>(bh::unsafe_access::storage(result));
    const auto layout = detail::make_axis_layout(old_axes);
    const auto rank   = layout.size();

    std::vector<std::size_t> iflow(rank);
    const auto target = [&](std::size_t lin) {
        for(std::size_t ax = 0; ax < rank; ++ax) {
            iflow[ax] = lin % layout[ax].extent;
            lin /= layout[ax].extent;
        }
        std::size_t out    = 0;
        std::size_t stride = 1;
        for(const auto d : c) {
            out += iflow[d] * stride;
            stride *= layout[d].extent;
        }
        return &out_map[out];
    };
    detail::merge_cells(map, target, [&out_map](auto&& finish) {
        for(auto& kv : out_map)
            finish(kv.second);
    });

    return result;
}

struct histogram_equal_fn {
    template <class H>
    bool operator()(const H& a, const H& b) const {
        return histogram_equal(a, b);
    }
};

// Route axis growth of a sparse histogram to detail::grow_sparse. These must
// come before the first fill of a sparse histogram is instantiated.
namespace boost {
namespace histogram {
namespace detail {

template <>
template <>
inline void storage_grower<vector_axis_variant>::apply(::storage::double_sparse& s,
                                                       const axis::index_type* shifts) {
    ::detail::grow_sparse(*this, s, shifts);
}

template <>
template <>
inline void storage_grower<vector_axis_variant>::apply(::storage::int64_sparse& s,
                                                       const axis::index_type* shifts) {
    ::detail::grow_sparse(*this, s, shifts);
}

template <>
template <>
inline void storage_grower<vector_axis_variant>::apply(::storage::weight_sparse& s,
                                                       const axis::index_type* shifts) {
    ::detail::grow_sparse(*this, s, shifts);
}

template <>
template <>
inline void storage_grower<vector_axis_variant>::apply(::storage::mean_sparse& s,
                                                       const axis::index_type* shifts) {
    ::detail::grow_sparse(*this, s, shifts);
}

template <>
template <>
inline void
storage_grower<vector_axis_variant>::apply(::storage::weighted_mean_sparse& s,
                                           const axis::index_type* shifts) {
    ::detail::grow_sparse(*this, s, shifts);
}

} // namespace detail
} // namespace histogram
} // namespace boost

/// Build a numpy object-dtype array for ragged (collector) storage. Each element is a
/// 1D array holding a copy of that bin's collected entries: float64 for the plain
/// collector, the registered (value, weight) structured dtype for the weighted
/// collector. The result has the same shape as the histogram axes; ``flow`` controls
/// inclusion of under/overflow bins. Unlike the buffer-protocol views of the other
/// storages, this returns copies, so it cannot be used to write back into the
/// histogram.
template <class Histogram>
py::object make_object_view(const Histogram& self, bool flow) {
    const auto rank = self.rank();

    std::vector<py::ssize_t> shape(rank);
    std::vector<py::ssize_t> offset(rank); // numpy position shift for underflow bins
    {
        unsigned d = 0;
        self.for_each_axis([&](const auto& ax) {
            const bool underflow
                = bh::axis::traits::options(ax) & bh::axis::option::underflow;
            shape[d]  = flow ? bh::axis::traits::extent(ax) : ax.size();
            offset[d] = (flow && underflow) ? 1 : 0;
            ++d;
        });
    }

    std::size_t total = 1;
    for(auto s : shape)
        total *= static_cast<std::size_t>(s);

    // C-order strides, in elements
    std::vector<std::size_t> cstride(rank, 1);
    for(int d = static_cast<int>(rank) - 2; d >= 0; --d) {
        const auto dd = static_cast<std::size_t>(d);
        cstride[dd]   = cstride[dd + 1] * static_cast<std::size_t>(shape[dd + 1]);
    }

    const py::object np = py::module::import("numpy");
    const py::array arr = np.attr("empty")(total, py::arg("dtype") = "object");

    for(auto&& x : bh::indexed(self, flow ? bh::coverage::all : bh::coverage::inner)) {
        std::size_t k = 0;
        for(unsigned d = 0; d < rank; ++d)
            k += static_cast<std::size_t>(x.index(d) + static_cast<int>(offset[d]))
                 * cstride[d];
        const auto& cell = *x;
        using element_t  = std::decay_t<decltype(*cell.data())>;
        const py::array_t<element_t> cell_arr(static_cast<py::ssize_t>(cell.size()),
                                              cell.data());
        arr.attr("__setitem__")(py::int_(k), cell_arr);
    }

    const py::tuple shape_tuple(rank);
    for(unsigned d = 0; d < rank; ++d)
        shape_tuple[d] = shape[d];
    return arr.attr("reshape")(shape_tuple);
}
