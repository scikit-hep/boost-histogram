// Copyright 2018-2019 Henry Schreiner and Hans Dembinski
//
// Distributed under the 3-Clause BSD License.  See accompanying
// file LICENSE or https://github.com/scikit-hep/boost-histogram for details.

#pragma once

#include <bh_python/pybind11.hpp>

#include <bh_python/accumulators/mean.hpp>
#include <bh_python/accumulators/weighted_collector.hpp>
#include <bh_python/accumulators/weighted_mean.hpp>
#include <bh_python/accumulators/weighted_sum.hpp>
#include <bh_python/multi_cell.hpp>

#include <boost/histogram/accumulators/collector.hpp>
#include <boost/histogram/accumulators/count.hpp>
#include <boost/histogram/storage_adaptor.hpp>
#include <boost/histogram/unlimited_storage.hpp>

#include <algorithm>
#include <boost/unordered/unordered_flat_map.hpp>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace storage {

// Sparse storage only allocates cells that are actually filled, by keeping them
// in a hash map keyed on the (flattened) bin index.
template <typename T>
using sparse_map = boost::unordered_flat_map<std::size_t, T>;

template <typename T>
using sparse_storage = bh::storage_adaptor<sparse_map<T>>;

// Names match Python names
using int64                = bh::dense_storage<int64_t>;
using atomic_int64         = bh::dense_storage<bh::accumulators::count<int64_t, true>>;
using double_              = bh::dense_storage<double>;
using unlimited            = bh::unlimited_storage<>;
using weight               = bh::dense_storage<accumulators::weighted_sum<double>>;
using multi_cell           = bh::multi_cell<double>;
using mean                 = bh::dense_storage<accumulators::mean<double>>;
using weighted_mean        = bh::dense_storage<accumulators::weighted_mean<double>>;
using double_sparse        = sparse_storage<double>;
using int64_sparse         = sparse_storage<int64_t>;
using weight_sparse        = sparse_storage<accumulators::weighted_sum<double>>;
using mean_sparse          = sparse_storage<accumulators::mean<double>>;
using weighted_mean_sparse = sparse_storage<accumulators::weighted_mean<double>>;
using collector = bh::dense_storage<bh::accumulators::collector<std::vector<double>>>;
using weighted_collector = bh::dense_storage<accumulators::weighted_collector<double>>;

// Scalar type a sparse cell is made of: the cell itself, or double for the
// accumulators (which are plain structs of doubles).
template <class T>
using sparse_scalar_t = std::conditional_t<std::is_arithmetic<T>::value, T, double>;

// Allow repr to show python name
template <class S>
inline const char* name() {
    return "unknown";
}

template <>
inline const char* name<int64>() {
    return "int64";
}

template <>
inline const char* name<atomic_int64>() {
    return "atomic_int64";
}

template <>
inline const char* name<double_>() {
    return "double";
}

template <>
inline const char* name<unlimited>() {
    return "unlimited";
}

template <>
inline const char* name<weight>() {
    return "weight";
}

template <>
inline const char* name<multi_cell>() {
    return "multi_cell";
}

template <>
inline const char* name<mean>() {
    return "mean";
}

template <>
inline const char* name<weighted_mean>() {
    return "weighted_mean";
}

template <>
inline const char* name<double_sparse>() {
    return "double_sparse";
}

template <>
inline const char* name<int64_sparse>() {
    return "int64_sparse";
}

template <>
inline const char* name<weight_sparse>() {
    return "weight_sparse";
}

template <>
inline const char* name<mean_sparse>() {
    return "mean_sparse";
}

template <>
inline const char* name<weighted_mean_sparse>() {
    return "weighted_mean_sparse";
}

template <>
inline const char* name<collector>() {
    return "collector";
}

template <>
inline const char* name<weighted_collector>() {
    return "weighted_collector";
}

} // namespace storage

// Workaround for Boost.Histogram <= 1.93: the map storage cell proxy forwards
// operator() to itself (endless recursion) instead of to the stored cell, so a
// fill with a sample never reaches a mean accumulator. Remove this when the
// fix is in the submodule.
namespace boost {
namespace histogram {
namespace detail {

template <>
template <class... Ts>
auto map_impl<::storage::sparse_map<::accumulators::mean<double>>>::reference::
operator()(const Ts&... args) -> decltype(std::declval<value_type>()(args...)) {
    using map_type = ::storage::sparse_map<::accumulators::mean<double>>;
    return static_cast<map_type&>(*map)[idx](args...);
}

template <>
template <class... Ts>
auto map_impl<::storage::sparse_map<::accumulators::weighted_mean<double>>>::reference::
operator()(const Ts&... args) -> decltype(std::declval<value_type>()(args...)) {
    using map_type = ::storage::sparse_map<::accumulators::weighted_mean<double>>;
    return static_cast<map_type&>(*map)[idx](args...);
}

} // namespace detail
} // namespace histogram
} // namespace boost

// It is very important that storages with accumulators have specialized serialization.
// No specializations needed for dense_storage<ArithmeticType> or unlimited_storage.

template <class Archive>
void save(Archive& ar, const storage::atomic_int64& s, unsigned /* version */) {
    // We cannot view the memory as a numpy array, because the internal layout of
    // std::atomic is undefined. So no reinterpret_casts are allowed.
    py::array_t<std::int64_t> a(static_cast<py::ssize_t>(s.size()));

    auto in_ptr   = s.begin();
    auto* out_ptr = a.mutable_data();
    for(; in_ptr != s.end(); ++in_ptr, ++out_ptr)
        *out_ptr = in_ptr->value();
    ar << a;
}

template <class Archive>
void load(Archive& ar, storage::atomic_int64& s, unsigned /* version */) {
    // data is stored as flat numpy array
    py::array_t<std::int64_t> a;
    ar >> a;
    s.resize(static_cast<std::size_t>(a.size()));
    // sadly we cannot move the memory from the numpy array into the vector
    std::copy(a.data(), a.data() + a.size(), s.data());
}

template <class Archive>
void save(Archive& ar,
          const bh::dense_storage<accumulators::weighted_sum<double>>& s,
          unsigned /* version */) {
    using T = accumulators::weighted_sum<double>;
    static_assert(std::is_standard_layout<T>::value
                      && std::is_trivially_copyable<T>::value
                      && sizeof(T) == 2 * sizeof(double),
                  "weighted_sum cannot be fast serialized");
    // view storage buffer as flat numpy array
    py::array_t<double> const a(static_cast<py::ssize_t>(s.size()) * 2,
                                reinterpret_cast<const double*>(s.data()));
    ar << a;
}

template <class Archive>
void load(Archive& ar,
          bh::dense_storage<accumulators::weighted_sum<double>>& s,
          unsigned /* version */) {
    // data is stored as flat numpy array
    py::array_t<double> a;
    ar >> a;
    if(a.size() % 2 != 0)
        throw std::runtime_error(
            "weighted_sum: serialized buffer size is not a multiple of 2");
    s.resize(static_cast<std::size_t>(a.size() / 2));
    // sadly we cannot move the memory from the numpy array into the vector
    std::copy(a.data(), a.data() + a.size(), reinterpret_cast<double*>(s.data()));
}

template <class Archive>
void save(Archive& ar,
          const bh::dense_storage<accumulators::mean<double>>& s,
          unsigned /* version */) {
    using T = accumulators::mean<double>;
    static_assert(std::is_standard_layout<T>::value
                      && std::is_trivially_copyable<T>::value
                      && sizeof(T) == 3 * sizeof(double),
                  "mean cannot be fast serialized");
    // view storage buffer as flat numpy array
    py::array_t<double> const a(static_cast<py::ssize_t>(s.size()) * 3,
                                reinterpret_cast<const double*>(s.data()));
    ar << a;
}

template <class Archive>
void load(Archive& ar,
          bh::dense_storage<accumulators::mean<double>>& s,
          unsigned /* version */) {
    // data is stored as flat numpy array
    py::array_t<double> a;
    ar >> a;
    if(a.size() % 3 != 0)
        throw std::runtime_error("mean: serialized buffer size is not a multiple of 3");
    s.resize(static_cast<std::size_t>(a.size() / 3));
    // sadly we cannot move the memory from the numpy array into the vector
    std::copy(a.data(), a.data() + a.size(), reinterpret_cast<double*>(s.data()));
}

template <class Archive>
void save(Archive& ar,
          const bh::dense_storage<accumulators::weighted_mean<double>>& s,
          unsigned /* version */) {
    using T = accumulators::weighted_mean<double>;
    static_assert(std::is_standard_layout<T>::value
                      && std::is_trivially_copyable<T>::value
                      && sizeof(T) == 4 * sizeof(double),
                  "weighted_mean cannot be fast serialized");
    // view storage buffer as flat numpy array
    py::array_t<double> const a(static_cast<py::ssize_t>(s.size()) * 4,
                                reinterpret_cast<const double*>(s.data()));
    ar << a;
}

template <class Archive>
void load(Archive& ar,
          bh::dense_storage<accumulators::weighted_mean<double>>& s,
          unsigned /* version */) {
    // data is stored as flat numpy array
    py::array_t<double> a;
    ar >> a;
    if(a.size() % 4 != 0)
        throw std::runtime_error(
            "weighted_mean: serialized buffer size is not a multiple of 4");
    s.resize(static_cast<std::size_t>(a.size() / 4));
    // sadly we cannot move the memory from the numpy array into the vector
    std::copy(a.data(), a.data() + a.size(), reinterpret_cast<double*>(s.data()));
}

// Sparse storage cannot be flat-serialized: its hash map only holds filled
// cells. We instead store the logical size plus parallel (key, value) arrays.
// An accumulator cell takes several consecutive scalars in the value array.
template <class Archive, class T>
void save(Archive& ar, const storage::sparse_storage<T>& s, unsigned /* version */) {
    using scalar = storage::sparse_scalar_t<T>;
    static_assert(std::is_trivially_copyable<T>::value
                      && sizeof(T) % sizeof(scalar) == 0,
                  "sparse cell cannot be fast serialized");
    // NOLINTNEXTLINE(bugprone-sizeof-expression): T may be scalar
    constexpr auto width = static_cast<py::ssize_t>(sizeof(T) / sizeof(scalar));

    const auto& map = s.node_access();
    const auto n    = static_cast<py::ssize_t>(map.size());

    py::array_t<std::uint64_t> keys(n);
    py::array_t<scalar> values(n * width);
    auto* kp = keys.mutable_data();
    auto* vp = values.mutable_data();
    {
        const py::gil_scoped_release release;
        for(const auto& kv : map) {
            *kp++ = static_cast<std::uint64_t>(kv.first);
            std::memcpy(vp, &kv.second, sizeof(T));
            vp += width;
        }
    }

    ar << static_cast<std::uint64_t>(s.size());
    ar << keys;
    ar << values;
}

template <class Archive, class T>
void load(Archive& ar, storage::sparse_storage<T>& s, unsigned /* version */) {
    using scalar   = storage::sparse_scalar_t<T>;
    using map_type = ::storage::sparse_map<T>;
    // NOLINTNEXTLINE(bugprone-sizeof-expression): T may be scalar
    constexpr auto width = static_cast<py::ssize_t>(sizeof(T) / sizeof(scalar));

    std::uint64_t logical_size = 0;
    py::array_t<std::uint64_t> keys;
    py::array_t<scalar> values;
    ar >> logical_size;
    ar >> keys;
    ar >> values;
    if(values.size() != keys.size() * width)
        throw std::runtime_error(
            "sparse: serialized keys and values have different lengths");

    // A pickle from a 64-bit host can address more bins than this one can.
    const auto size = static_cast<std::size_t>(logical_size);
    if(static_cast<std::uint64_t>(size) != logical_size)
        throw std::overflow_error(
            "sparse: serialized histogram has too many bins for this platform");
    const auto* kp = keys.data();
    const auto* vp = values.data();
    // The arrays are read as plain memory from here on.
    const py::gil_scoped_release release;
    if(std::any_of(kp, kp + keys.size(), [logical_size](std::uint64_t key) {
           return key >= logical_size;
       }))
        throw std::runtime_error("sparse: serialized key is outside the histogram");

    s.reset(size);
    auto& map = static_cast<map_type&>(s);
    map.reserve(static_cast<std::size_t>(keys.size()));
    for(py::ssize_t i = 0; i < keys.size(); ++i, vp += width) {
        T cell;
        std::memcpy(static_cast<void*>(&cell), vp, sizeof(T));
        map.emplace(static_cast<std::size_t>(kp[i]), cell);
    }
}

// Validate per-bin counts coming from an untrusted (e.g. pickled) buffer before they
// are used as lengths into the flat value/weight arrays: every count must be
// non-negative and the accumulated total must exactly match the content length,
// guarding against negative counts wrapping to huge sizes and out-of-bounds reads.
inline void validate_collector_counts(const py::array_t<std::int64_t>& counts,
                                      py::ssize_t expected) {
    const auto n          = static_cast<std::size_t>(counts.size());
    const auto* count_ptr = counts.data();
    std::size_t total     = 0;
    for(std::size_t i = 0; i < n; ++i) {
        const auto c = count_ptr[i];
        if(c < 0)
            throw std::runtime_error("collector: serialized bin count is negative");
        const auto uc = static_cast<std::size_t>(c);
        if(uc > static_cast<std::size_t>(expected) - total)
            throw std::runtime_error(
                "collector: serialized bin counts exceed value buffer length");
        total += uc;
    }
    if(total != static_cast<std::size_t>(expected))
        throw std::runtime_error(
            "collector: serialized bin counts do not match value buffer length");
}

// The collector storage holds a variable-length std::vector<double> per bin, so it
// cannot be viewed as a flat numpy array like the other accumulators. We serialize it
// as a numpy array of per-bin counts plus a single numpy array of all values
// concatenated (the same offsets+content layout a future Awkward conversion would use).
template <class Archive>
void save(Archive& ar, const storage::collector& s, unsigned /* version */) {
    const auto n = s.size();
    py::array_t<std::int64_t> counts(static_cast<py::ssize_t>(n));
    auto* count_ptr   = counts.mutable_data();
    std::size_t total = 0;
    for(std::size_t i = 0; i < n; ++i) {
        const auto c = s[i].size();
        count_ptr[i] = static_cast<std::int64_t>(c);
        total += c;
    }
    py::array_t<double> values(static_cast<py::ssize_t>(total));
    auto* value_ptr = values.mutable_data();
    for(std::size_t i = 0; i < n; ++i) {
        const auto& cell = s[i];
        std::copy(cell.data(), cell.data() + cell.size(), value_ptr);
        value_ptr += cell.size();
    }
    ar << counts;
    ar << values;
}

template <class Archive>
void load(Archive& ar, storage::collector& s, unsigned /* version */) {
    py::array_t<std::int64_t> counts;
    py::array_t<double> values;
    ar >> counts;
    ar >> values;
    const auto n = static_cast<std::size_t>(counts.size());
    validate_collector_counts(counts, values.size());
    s.resize(n);
    const auto* count_ptr = counts.data();
    const auto* value_ptr = values.data();
    using collector_t     = bh::accumulators::collector<std::vector<double>>;
    for(std::size_t i = 0; i < n; ++i) {
        const auto c = static_cast<std::size_t>(count_ptr[i]);
        s[i]         = collector_t(value_ptr, value_ptr + c);
        value_ptr += c;
    }
}

// Same offsets+content layout as the collector above, with the per-bin
// (value, weight) pairs split into two flat numpy arrays.
template <class Archive>
void save(Archive& ar, const storage::weighted_collector& s, unsigned /* version */) {
    const auto n = s.size();
    py::array_t<std::int64_t> counts(static_cast<py::ssize_t>(n));
    auto* count_ptr   = counts.mutable_data();
    std::size_t total = 0;
    for(std::size_t i = 0; i < n; ++i) {
        const auto c = s[i].size();
        count_ptr[i] = static_cast<std::int64_t>(c);
        total += c;
    }
    py::array_t<double> values(static_cast<py::ssize_t>(total));
    py::array_t<double> weights(static_cast<py::ssize_t>(total));
    auto* value_ptr  = values.mutable_data();
    auto* weight_ptr = weights.mutable_data();
    for(std::size_t i = 0; i < n; ++i) {
        for(const auto& e : s[i]) {
            *value_ptr++  = e.value;
            *weight_ptr++ = e.weight;
        }
    }
    ar << counts;
    ar << values;
    ar << weights;
}

template <class Archive>
void load(Archive& ar, storage::weighted_collector& s, unsigned /* version */) {
    py::array_t<std::int64_t> counts;
    py::array_t<double> values;
    py::array_t<double> weights;
    ar >> counts;
    ar >> values;
    ar >> weights;
    if(weights.size() != values.size())
        throw std::runtime_error(
            "weighted_collector: value and weight buffers differ in length");
    const auto n = static_cast<std::size_t>(counts.size());
    validate_collector_counts(counts, values.size());
    s.resize(n);
    const auto* count_ptr  = counts.data();
    const auto* value_ptr  = values.data();
    const auto* weight_ptr = weights.data();
    using collector_t      = accumulators::weighted_collector<double>;
    for(std::size_t i = 0; i < n; ++i) {
        const auto c = static_cast<std::size_t>(count_ptr[i]);
        typename collector_t::container_type cont;
        cont.reserve(c);
        for(std::size_t j = 0; j < c; ++j)
            cont.emplace_back(value_ptr[j], weight_ptr[j]);
        value_ptr += c;
        weight_ptr += c;
        s[i] = collector_t(std::move(cont));
    }
}

namespace pybind11 {
namespace detail {
/// Allow a Python int to implicitly convert to an atomic int in C++
template <>
struct type_caster<storage::atomic_int64::value_type> {
    PYBIND11_TYPE_CASTER(storage::atomic_int64::value_type, _("atomic_int64"));

    bool load(handle src, bool) {
        auto* ptr = PyNumber_Long(src.ptr());
        if(ptr == nullptr)
            return false;
        value = PyLong_AsLongLong(ptr);
        Py_DECREF(ptr);
        return PyErr_Occurred() == nullptr;
    }

    static handle cast(const storage::atomic_int64::value_type& src,
                       return_value_policy /* policy */,
                       handle /* parent */) {
        return PyLong_FromLongLong(src.value());
    }
};
} // namespace detail
} // namespace pybind11
