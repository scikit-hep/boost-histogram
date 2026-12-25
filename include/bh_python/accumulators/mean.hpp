// Copyright 2015-2019 Hans Dembinski and Henry Schreiner
//
// Distributed under the Boost Software License, version 1.0.
// (See accompanying file LICENSE_1_0.txt
// or copy at http://www.boost.org/LICENSE_1_0.txt)
//
// Based on boost/histogram/accumulators/mean.hpp
// Changes:
//  * Internal values are public for access from Python
//  * A special constructor added for construction from Python

#pragma once

#include <bh_python/accumulators/combined_mean.hpp>
#include <boost/core/nvp.hpp>
#include <boost/histogram/weight.hpp>

#include <cmath>
#include <limits>

namespace accumulators {

/** Calculates mean and variance of sample.

  Uses Welford's incremental algorithm to improve the numerical
  stability of mean and variance computation.
*/
template <class ValueType>
struct mean {
    using value_type      = ValueType;
    using const_reference = const value_type&;

    mean() = default;

    mean(const value_type& n,
         const value_type& mean,
         const value_type& variance) noexcept
        : count(n)
        , value(mean)
        , _sum_of_deltas_squared(variance * (n - 1)) {}

    mean(const value_type& sum,
         const value_type& mean,
         const value_type& _sum_of_deltas_squared,
         bool /* Tag to trigger python internal constructor */)
        : count(sum)
        , value(mean)
        , _sum_of_deltas_squared(_sum_of_deltas_squared) {}

    void operator()(const value_type& x) noexcept {
        count += static_cast<value_type>(1);
        const auto delta = x - value;
        value += delta / count;
        _sum_of_deltas_squared += delta * (x - value);
    }

    void operator()(const boost::histogram::weight_type<value_type>& w,
                    const value_type& x) noexcept {
        count += w.value;
        const auto delta = x - value;
        value += w.value * delta / count;
        _sum_of_deltas_squared += w.value * delta * (x - value);
    }

    mean& operator+=(const mean& rhs) noexcept {
        // A zero count with a NaN mean marks samples lost in an earlier merge.
        if(count == 0 || rhs.count == 0) {
            const bool lost = (count == 0 && std::isnan(value))
                              || (rhs.count == 0 && std::isnan(rhs.value));
            if(rhs.count != 0)
                *this = rhs;
            if(lost)
                set_mean_lost();
            return *this;
        }

        const auto mu1 = value;
        const auto mu2 = rhs.value;
        const auto n1  = count;
        const auto n2  = rhs.count;

        count += rhs.count;
        if(count == 0) {
            set_mean_lost();
            return *this;
        }

        value = detail::combined_mean(n1, mu1, n2, mu2, count);
        _sum_of_deltas_squared += rhs._sum_of_deltas_squared;
        _sum_of_deltas_squared
            += n1 * (value - mu1) * (value - mu1) + n2 * (value - mu2) * (value - mu2);

        return *this;
    }

    mean& operator*=(const value_type& s) noexcept {
        value *= s;
        _sum_of_deltas_squared *= s * s;
        return *this;
    }

    bool operator==(const mean& rhs) const noexcept {
        return count == rhs.count && value == rhs.value
               && _sum_of_deltas_squared == rhs._sum_of_deltas_squared;
    }

    bool operator!=(const mean& rhs) const noexcept { return !operator==(rhs); }

    value_type variance() const noexcept {
        if(count <= 1)
            return std::numeric_limits<value_type>::quiet_NaN();
        return _sum_of_deltas_squared / (count - 1);
    }

    template <class Archive>
    void serialize(Archive& ar, unsigned) {
        ar& boost::make_nvp("count", count);
        ar& boost::make_nvp("value", value);
        ar& boost::make_nvp("_sum_of_deltas_squared", _sum_of_deltas_squared);
    }

    void set_mean_lost() noexcept {
        value                  = std::numeric_limits<value_type>::quiet_NaN();
        _sum_of_deltas_squared = value;
    }

    value_type count{};
    value_type value{};
    value_type _sum_of_deltas_squared{};
};

} // namespace accumulators
