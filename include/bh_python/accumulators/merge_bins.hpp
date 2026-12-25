// Distributed under the Boost Software License, version 1.0.
// (See accompanying file LICENSE_1_0.txt or copy at
// https://www.boost.org/LICENSE_1_0.txt)

#pragma once

#include <bh_python/accumulators/mean.hpp>
#include <bh_python/accumulators/weighted_mean.hpp>

namespace accumulators {

/// Merge any number of bins.
template <class T>
class bin_merger {
  public:
    void operator+=(const T& bin) { sum_ += bin; }
    T result() const { return sum_; }

  private:
    T sum_{};
};

namespace detail {

/// A partial merge with zero total weight loses its mean. Merging positive and
/// negative weights separately means only the final total can cancel. Bins with
/// zero total weight have no usable mean, so they add only their squared weights.
template <class T>
class signed_bin_merger {
  public:
    void operator+=(const T& bin) {
        const auto w = weight(bin);
        if(w == 0)
            zero_ += bin;
        else if(w < 0)
            negative_ += bin;
        else
            positive_ += bin;
    }

    T result() const {
        if(weight(positive_) == 0 && weight(negative_) == 0)
            return zero_;
        T total = positive_;
        total += negative_;
        add_squared_weights(total, zero_);
        return total;
    }

  private:
    template <class V>
    static V weight(const mean<V>& x) {
        return x.count;
    }
    template <class V>
    static V weight(const weighted_mean<V>& x) {
        return x.sum_of_weights;
    }

    template <class V>
    static void add_squared_weights(mean<V>&, const mean<V>&) {}
    template <class V>
    static void add_squared_weights(weighted_mean<V>& to,
                                    const weighted_mean<V>& from) {
        to.sum_of_weights_squared += from.sum_of_weights_squared;
    }

    T positive_{};
    T negative_{};
    T zero_{};
};

} // namespace detail

template <class V>
class bin_merger<mean<V>> : public detail::signed_bin_merger<mean<V>> {};

template <class V>
class bin_merger<weighted_mean<V>>
    : public detail::signed_bin_merger<weighted_mean<V>> {};

} // namespace accumulators
