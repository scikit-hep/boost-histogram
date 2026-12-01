// Distributed under the Boost Software License, version 1.0.
// (See accompanying file LICENSE_1_0.txt or copy at
// https://www.boost.org/LICENSE_1_0.txt)

#pragma once

#include <cmath>

namespace accumulators {
namespace detail {

template <class T>
T combined_mean(T n1, T mu1, T n2, T mu2, T total) noexcept {
    if(total != 0 && mu1 == mu2)
        return mu1;

    const auto weighted_sum = (n1 * mu1) + (n2 * mu2);
    if(!std::isfinite(weighted_sum) && std::isfinite(total) && total != 0)
        return ((n1 / total) * mu1) + ((n2 / total) * mu2);
    return weighted_sum / total;
}

} // namespace detail
} // namespace accumulators
