// Copyright 2018-2019 Henry Schreiner and Hans Dembinski
//
// Distributed under the 3-Clause BSD License.  See accompanying
// file LICENSE or https://github.com/scikit-hep/boost-histogram for details.

#pragma once

#include <bh_python/pybind11.hpp>

#include <bh_python/array_like.hpp>
#include <bh_python/axis.hpp>
#include <bh_python/def_eq.hpp>
#include <bh_python/fill.hpp>
#include <bh_python/make_pickle.hpp>

#include <boost/histogram/axis/ostream.hpp>
#include <boost/histogram/axis/traits.hpp>
#include <boost/histogram/detail/iterator_adaptor.hpp>

#include <pybind11/eval.h>
#include <pybind11/numpy.h>
#include <pybind11/type_caster_pyobject_ptr.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef __cpp_noexcept_function_type
#define BHP_NOEXCEPT_17 noexcept
#else
#define BHP_NOEXCEPT_17
#endif

template <class T>
auto vectorize_index(T input) {
    return py::vectorize(input);
}

namespace detail {
template <class T>
decltype(auto) axis_cast(py::handle x) {
    return special_cast<T>(x);
}

template <>
inline decltype(auto) axis_cast<int>(py::handle x) {
    if(py::isinstance<py::int_>(x))
        return py::cast<int>(x); // overflow raises here

    auto val  = py::cast<double>(x);
    auto ival = static_cast<int>(val);

    if(static_cast<double>(ival) == val)
        return ival;

    throw py::type_error(py::str("cannot cast {} to int").format(val));
}
} // namespace detail

// we overload vectorize index for the integer axis, whose value type is int
template <class Options>
auto vectorize_index(int (bh::axis::integer<int, metadata_t, Options>::*pindex)(int)
                         const BHP_NOEXCEPT_17) {
    using A      = bh::axis::integer<int, metadata_t, Options>;
    auto indexer = py::vectorize(pindex);
    return [indexer](const A& self, const py::object& arg) mutable -> py::object {
        auto array = py::array::ensure(arg);
        // integer input is range checked; anything else keeps the NumPy cast
        if(array && (array.dtype().kind() == 'i' || array.dtype().kind() == 'u'))
            return indexer(&self, detail::special_cast<detail::c_array_t<int>>(array));
        return indexer(&self, py::cast<detail::c_array_t<int>>(arg));
    };
}

// we overload vectorize index for category axis
template <class T, class Options>
auto vectorize_index(int (bh::axis::category<T, metadata_t, Options>::*pindex)(const T&)
                         const BHP_NOEXCEPT_17) {
    return [pindex](const bh::axis::category<T, metadata_t, Options>& self,
                    const py::object& arg) -> py::object {
        auto index = std::mem_fn(pindex);

        if(detail::is_value<T>(arg)) {
            auto index_value = index(self, detail::axis_cast<T>(arg));
            if(index_value >= self.size())
                throw pybind11::key_error(py::str("{!r} not in axis").format(arg));
            return py::cast(index_value);
        }

        auto indices = array_like<int>(arg);
        auto values  = detail::special_cast<detail::c_array_t<T>>(arg);

        auto* ip = indices.mutable_data();
        auto vp  = values.data();
        for(std::size_t i = 0, n = values.size(); i < n; ++i) {
            ip[i] = index(self, vp[i]);
            if(ip[i] >= self.size())
                throw pybind11::key_error(py::str("{!r} not in axis").format(vp[i]));
        }

        return indices;
    };
}

template <class T>
auto vectorize_value(T input) {
    return py::vectorize(input);
}

namespace detail {
template <class A, class Value>
auto category_value_element(Value value, std::true_type /* object result */) {
    return [value](const A* self, std::int64_t i) -> PyObject* {
        if(i < 0 || i >= self->size())
            throw py::index_error("category index out of range");
        return py::cast(value(*self, static_cast<int>(i))).release().ptr();
    };
}

template <class A, class Value>
auto category_value_element(Value value, std::false_type /* object result */) {
    return [value](const A* self, std::int64_t i) {
        if(i < 0 || i >= self->size())
            throw py::index_error("category index out of range");
        return value(*self, static_cast<int>(i));
    };
}

/// Convert each element with __index__. NumPy infers float64 or object for some
/// sequences that hold only integers, like mixed signed and unsigned scalars.
inline py::array_t<std::int64_t> category_index_elements(const py::object& arg,
                                                         int size) {
    const auto type_error = [&arg] {
        return py::type_error(
            py::str("category indices must be integers, not {}").format(arg));
    };
    py::array objects;
    try {
        objects = py::module_::import("numpy").attr("asarray")(
            arg, py::arg("dtype") = py::dtype("O"));
    } catch(py::error_already_set&) {
        throw type_error(); // ragged input
    }
    const auto flat = py::array::ensure(objects.attr("ravel")());
    const std::vector<py::ssize_t> shape(objects.shape(),
                                         objects.shape() + objects.ndim());
    py::array_t<std::int64_t> out(shape);
    auto* op = out.mutable_data();
    for(py::ssize_t i = 0, n = flat.size(); i < n; ++i) {
        const auto item = py::reinterpret_borrow<py::object>(
            *static_cast<PyObject* const*>(flat.data(i)));
        const auto index
            = py::reinterpret_steal<py::object>(PyNumber_Index(item.ptr()));
        if(!index) {
            PyErr_Clear();
            throw type_error();
        }
        int overflow = 0;
        const auto v = PyLong_AsLongLongAndOverflow(index.ptr(), &overflow);
        // Map values outside int64 to an index that is out of range.
        if(overflow != 0)
            op[i] = overflow > 0 ? size : -1;
        else
            op[i] = v;
    }
    return out;
}

inline py::object category_value_result(const py::object& result,
                                        std::true_type /* object result */) {
    const auto dtype = py::module_::import("numpy.dtypes").attr("StringDType")();
    return result.attr("astype")(dtype);
}

inline py::object category_value_result(py::object result,
                                        std::false_type /* object result */) {
    return result;
}
} // namespace detail

// we overload vectorize value for category axis
template <class R, class U, class Options>
auto vectorize_value(R (bh::axis::category<U, metadata_t, Options>::*pvalue)(int)
                         const) {
    using A    = bh::axis::category<U, metadata_t, Options>;
    auto value = std::mem_fn(pvalue);
    // the element function takes a pointer, not const A&: vectorize fails to
    // compile with const refs (pybind11 3.1)
    using is_string = std::is_same<U, std::string>;
    auto vvalue = py::vectorize(detail::category_value_element<A>(value, is_string{}));
    return [value, vvalue](const A& self, const py::object& arg) mutable -> py::object {
        // only objects with __index__ (or integer arrays) are indices
        auto array = py::array::ensure(arg);
        if(array && array.ndim() == 0) {
            const auto i = PyNumber_AsSsize_t(arg.ptr(), nullptr);
            if(i == -1 && PyErr_Occurred())
                throw py::error_already_set();
            if(i < 0 || i >= self.size())
                throw py::index_error("category index out of range");
            return py::cast(value(self, static_cast<int>(i)));
        }
        auto kind = array ? array.dtype().kind() : '\0';
        // An explicit float array is never valid; an inferred one can be.
        if(array && array.size() != 0
           && (kind == 'O' || (kind == 'f' && !py::isinstance<py::array>(arg)))) {
            array = detail::category_index_elements(arg, self.size());
            kind  = 'i';
        }
        if(!array || (array.size() != 0 && kind != 'i' && kind != 'u'))
            throw py::type_error(
                py::str("category indices must be integers, not {}").format(arg));
        // Keep uint64 indices past the end from wrapping to negative int64.
        if(kind == 'u' && array.itemsize() == 8)
            array = array.attr("clip")(py::none(), self.size());
        return detail::category_value_result(vvalue(&self, array), is_string{});
    };
}

#undef BHP_NOEXCEPT_17

/// Add helpers common to all axis types
template <class A, class... Args>
py::class_<A> register_axis(py::module& m, Args&&... args) {
    py::class_<A> ax(m, axis::string_name<A>(), std::forward<Args>(args)...);

    def_eq(ax);

    ax.def("__repr__", &shift_to_string<A>)

        .def_property_readonly("traits_underflow",
                               [](const A& self) {
                                   return static_cast<bool>(
                                       self.options() & bh::axis::option::underflow);
                               })
        .def_property_readonly("traits_overflow",
                               [](const A& self) {
                                   return static_cast<bool>(
                                       self.options() & bh::axis::option::overflow);
                               })
        .def_property_readonly("traits_circular",
                               [](const A& self) {
                                   return static_cast<bool>(
                                       self.options() & bh::axis::option::circular);
                               })
        .def_property_readonly("traits_growth",
                               [](const A& self) {
                                   return static_cast<bool>(self.options()
                                                            & bh::axis::option::growth);
                               })
        .def_property_readonly(
            "traits_continuous",
            [](const A& self) { return bh::axis::traits::continuous(self); })
        .def_property_readonly(
            "traits_ordered",
            [](const A& self) { return bh::axis::traits::ordered(self); })

        .def_property(
            "raw_metadata",
            // Return the actual held dict (not a metadata_t copy, which
            // would now be an independent dict): callers rely on repeated
            // .raw_metadata accesses returning the identical object.
            [](const A& self) -> const py::object& {
                const py::gil_scoped_acquire gil;
                return self.metadata().unguarded_obj();
            },
            [](A& self, metadata_t label) { self.metadata() = std::move(label); },
            "Set the metadata")

        .def_property_readonly(
            "size",
            [](const A& ob) { return ob.size(); },
            "Returns the number of bins excluding under- and overflow")

        .def_property_readonly(
            "extent",
            &bh::axis::traits::extent<A>,
            "Returns the number of bins including under- and overflow")

        .def("__copy__", [](const A& self) { return A(self); })
        .def("__deepcopy__",
             [](const A& self, const py::object& memo) {
                 auto a        = std::make_unique<A>(self);
                 a->metadata() = deep_copy_metadata(a->metadata(), memo);
                 return a;
             })

        .def(
            "bin",
            [](const A& ax, int i) {
                const bh::axis::index_type begin
                    = bh::axis::traits::get_options<A>::test(
                          bh::axis::option::underflow)
                          ? -1
                          : 0;
                const bh::axis::index_type end
                    = bh::axis::traits::get_options<A>::test(bh::axis::option::overflow)
                          ? ax.size() + 1
                          : ax.size();
                if(begin <= i && i < end)
                    return axis::unchecked_bin<A>(ax, i);
                throw py::index_error();
            },
            "i"_a,
            "Return bin at index (-1 accesses underflow bin, size access overflow)")

        .def(
            "__iter__",
            [](const A& ax) {
                struct iterator
                    : bh::detail::iterator_adaptor<iterator, int, py::object> {
                    const A& axis_;
                    iterator(const A& axis, int idx)
                        : iterator::iterator_adaptor_(idx)
                        , axis_(axis) {}

                    auto operator*() const {
                        return axis::unchecked_bin<A>(axis_, this->base());
                    }
                };

                iterator begin(ax, 0);
                iterator end(ax, ax.size());
                return py::make_iterator(std::move(begin), std::move(end));
            },
            py::keep_alive<0, 1>())

        // This is a property because we hide the flow bins consistently here.
        // Users should use histogram.to_numpy(True) to get a consistent representation
        // of edges and the cell matrix, where we can guarantee that both are in sync.
        .def_property_readonly(
            "edges",
            [](const A& ax) { return axis::edges(ax, false); },
            "Return bin edges")
        .def_property_readonly("centers", &axis::centers<A>, "Return bin centers")
        .def_property_readonly("widths", &axis::widths<A>, "Return bin widths")

        .def("index",
             vectorize_index(&A::index),
             "Index for value (or values) on the axis")
        .def("value", vectorize_value(&A::value), "Value at index (or indices)")

        .def(make_pickle<A>());

    return ax;
}
