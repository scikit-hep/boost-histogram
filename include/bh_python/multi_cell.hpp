#ifndef BOOST_HISTOGRAM_MULTI_CELL_HPP
#define BOOST_HISTOGRAM_MULTI_CELL_HPP

#include <algorithm>
#include <boost/core/nvp.hpp>
#include <boost/core/span.hpp>
#include <boost/histogram.hpp>
#include <boost/histogram/detail/iterator_adaptor.hpp>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace boost {
namespace histogram {

template <class T, class BASE>
struct multi_cell_base : public BASE {
    using BASE::BASE;

    template <class S>
    bool operator==(const S& values) const {
        if(values.size() != this->size())
            return false;

        return std::equal(this->begin(), this->end(), values.begin());
    }

    template <class S>
    bool operator!=(const S& values) const {
        return !operator==(values);
    }
};

template <class T>
struct multi_cell_reference : public multi_cell_base<T, boost::span<T>> {
    // using boost::span<T>::span;
    using multi_cell_base<T, boost::span<T>>::multi_cell_base;

    // Copy construction rebinds the view (proxy-reference semantics), so that a
    // reference refers to the same cells as the one it was copied from.
    multi_cell_reference(const multi_cell_reference&) = default;

    void operator()(const boost::span<T> values) { operator+=(values); }

    void operator+=(const boost::span<T> values) {
        if(values.size() != this->size())
            throw std::range_error("size does not match for += ref");
        auto it = this->begin();
        for(const T& x : values)
            *it++ += x;
    }

    void operator-=(const boost::span<T> values) {
        if(values.size() != this->size())
            throw std::range_error("size does not match for -= ref");
        auto it = this->begin();
        for(const T& x : values)
            *it++ -= x;
    }

    template <class S>
    multi_cell_reference& operator=(const S& values) {
        if(values.size() != this->size())
            throw std::range_error("size does not match for = ref");
        auto it = this->begin();
        for(const T& x : values)
            *it++ = x;
        return *this;
    }

    // Assignment writes through to the referenced cells (proxy-reference
    // semantics), it does not rebind the view. This overload must be provided
    // explicitly: the templated operator= above does not suppress the implicitly
    // declared copy-assignment operator, and that compiler-generated one (which
    // rebinds the span and thus discards the write) would otherwise win overload
    // resolution whenever the right-hand side is another multi_cell_reference.
    // boost::histogram relies on write-through assignment when it relocates cells
    // during axis growth (detail::storage_grower::apply does `*new = *old`);
    // without this overload every growth silently zeroes the existing contents.
    multi_cell_reference& operator=(const multi_cell_reference& values) {
        if(values.size() != this->size())
            throw std::range_error("size does not match for = ref");
        std::copy(values.begin(), values.end(), this->begin());
        return *this;
    }
};

template <class T>
struct multi_cell_value : public multi_cell_base<T, std::vector<T>> {
    using multi_cell_base<T, std::vector<T>>::multi_cell_base;

    explicit multi_cell_value(const boost::span<T> values) {
        this->assign(values.begin(), values.end());
    }
    multi_cell_value() = default;

    void operator()(const boost::span<T>& values) { operator+=(values); }

    void operator+=(const boost::span<T>& values) {
        if(values.size() != this->size()) {
            if(this->size() > 0) {
                throw std::range_error("size does not match for += val");
            }
            this->assign(values.begin(), values.end());
            return;
        }
        auto it = this->begin();
        for(const T& x : values)
            *it++ += x;
    }

    void operator-=(const boost::span<T>& values) {
        if(values.size() != this->size()) {
            if(this->size() > 0) {
                throw std::range_error("size does not match for -= val");
            }
            // Subtracting into an uninitialized cell yields the negation.
            this->resize(values.size());
            auto it = this->begin();
            for(const T& x : values)
                *it++ = -x;
            return;
        }
        auto it = this->begin();
        for(const T& x : values)
            *it++ -= x;
    }

    template <class S>
    multi_cell_value& operator=(const S values) {
        this->assign(values.begin(), values.end());
        return *this;
    }
};

template <class ElementType = double>
class multi_cell {
  public:
    using element_type    = ElementType;
    using value_type      = multi_cell_value<element_type>;
    using reference       = multi_cell_reference<element_type>;
    using const_reference = const reference;

    template <class Value, class Reference, class MWPtr>
    struct iterator_base
        : public detail::iterator_adaptor<iterator_base<Value, Reference, MWPtr>,
                                          std::size_t,
                                          Reference> {
        using base_type
            = detail::iterator_adaptor<iterator_base<Value, Reference, MWPtr>,
                                       std::size_t,
                                       Reference>;

        iterator_base() = default;
        iterator_base(const iterator_base& other)
            : iterator_base(other.par_, other.base()) {}
        iterator_base(MWPtr par, std::size_t idx)
            : base_type{idx}
            , par_{par} {}

        iterator_base& operator=(const iterator_base& other) = default;

        decltype(auto) operator*() const {
            return Reference{par_->buffer_.get() + this->base() * par_->nelem_,
                             par_->nelem_};
        }

        MWPtr par_ = nullptr;
    };

    using iterator = iterator_base<value_type, reference, multi_cell*>;
    using const_iterator
        = iterator_base<const value_type, const_reference, const multi_cell*>;

    static constexpr bool has_threading_support() { return false; }

    explicit multi_cell(const std::size_t k = 0)
        : nelem_{k} {}

    multi_cell(const multi_cell& other) { *this = other; }

    multi_cell& operator=(const multi_cell& other) {
        // Protect against self assignment
        if(this == &other) {
            return *this;
        }
        nelem_ = other.nelem_;
        reset(other.size_);
        std::copy(
            other.buffer_.get(), other.buffer_.get() + size_ * nelem_, buffer_.get());
        return *this;
    }

    // Without these the buffer is deep copied on reduce, project and init
    multi_cell(multi_cell&& other) noexcept
        : size_{other.size_}
        , nelem_{other.nelem_}
        , buffer_{std::move(other.buffer_)} {
        other.size_ = 0;
    }

    multi_cell& operator=(multi_cell&& other) noexcept {
        if(this != &other) {
            size_       = other.size_;
            nelem_      = other.nelem_;
            buffer_     = std::move(other.buffer_);
            other.size_ = 0;
        }
        return *this;
    }

    std::size_t size() const { return size_; }

    std::size_t nelem() const { return nelem_; }

    void reset(std::size_t n) {
        size_ = n;
        buffer_.reset(new element_type[size_ * nelem_]);
        default_fill();
    }

    void reset_nelem(std::size_t n) {
        nelem_ = n;
        reset(size_);
    }

    template <class T                                               = element_type,
              std::enable_if_t<!std::is_arithmetic<T>::value, bool> = true>
    void default_fill() {}

    template <class T                                              = element_type,
              std::enable_if_t<std::is_arithmetic<T>::value, bool> = true>
    void default_fill() {
        std::fill_n(buffer_.get(), size_ * nelem_, 0);
    }

    iterator begin() { return {this, 0}; }
    iterator end() { return {this, size_}; }

    const_iterator begin() const { return {this, 0}; }
    const_iterator end() const { return {this, size_}; }

    reference operator[](std::size_t i) {
        return reference{buffer_.get() + i * nelem_, nelem_};
    }
    const_reference operator[](std::size_t i) const {
        return const_reference{buffer_.get() + i * nelem_, nelem_};
    }

    template <class T>
    bool operator==(const multi_cell<T>& other) const {
        if(size_ * nelem_ != other.size_ * other.nelem_)
            return false;
        return std::equal(
            buffer_.get(), buffer_.get() + size_ * nelem_, other.buffer_.get());
    }

    template <class T>
    bool operator!=(const multi_cell<T>& other) const {
        return !operator==(other);
    }

    template <class T>
    void operator+=(const multi_cell<T>& other) {
        if(size_ * nelem_ != other.size_ * other.nelem_) {
            throw std::range_error("size does not match");
        }
        for(std::size_t i = 0; i < size_ * nelem_; i++) {
            buffer_[i] += other.buffer_[i];
        }
    }

    template <class T>
    void operator-=(const multi_cell<T>& other) {
        if(size_ * nelem_ != other.size_ * other.nelem_) {
            throw std::range_error("size does not match");
        }
        for(std::size_t i = 0; i < size_ * nelem_; i++) {
            buffer_[i] -= other.buffer_[i];
        }
    }

    template <class Archive>
    void serialize(Archive& ar, unsigned /* version */) {
        ar& make_nvp("size", size_);
        ar& make_nvp("nelem", nelem_);
        std::vector<element_type> w;
        if(Archive::is_loading::value) {
            ar& make_nvp("buffer", w);
            if(w.size() != size_ * nelem_)
                throw std::runtime_error(
                    "multi_cell: serialized buffer size does not match size * nelem");
            reset(size_);
            std::swap_ranges(buffer_.get(), buffer_.get() + size_ * nelem_, w.data());
        } else {
            w.assign(buffer_.get(), buffer_.get() + size_ * nelem_);
            ar& make_nvp("buffer", w);
        }
    }

    element_type* get_buffer() { return buffer_.get(); }

  private:
    std::size_t size_  = 0; // Number of bins
    std::size_t nelem_ = 0; // Number of cells per bin
    std::unique_ptr<element_type[]> buffer_;
};

template <class T>
std::ostream& operator<<(std::ostream& os, const multi_cell_value<T>& v) {
    os << "multi_cell_value(";
    bool first = true;
    for(const T& x : v)
        if(first) {
            first = false;
            os << x;
        } else
            os << ", " << x;
    os << ")";
    return os;
}

template <class T>
std::ostream& operator<<(std::ostream& os, const multi_cell_reference<T>& v) {
    os << "multi_cell_reference(";
    bool first = true;
    for(const T& x : v)
        if(first) {
            first = false;
            os << x;
        } else
            os << ", " << x;
    os << ")";
    return os;
}

template <class T>
std::ostream& operator<<(std::ostream& os, const multi_cell<T>& v) {
    os << "multi_cell(\n";
    int index = 0;
    for(const multi_cell_reference<T>& x : v) {
        os << "Index " << index << ": " << x << "\n";
        index++;
    }
    os << ")";
    return os;
}

/**
 * Overload the make_default_impl function to default initialize multi cell storage
 * with the number of cells per bin from the old storage that is used as a reference.
 * Otherwise, the number of cells would not be set and subsequent operations with the
 * new storage would fail as it would be default initialized with 0 cells per bin.
 */
template <class T>
multi_cell<T> make_default_impl(const multi_cell<T>& old_storage, float) {
    using S = multi_cell<T>;
    return S{old_storage.nelem()};
}

} // namespace histogram
} // namespace boost

#endif
