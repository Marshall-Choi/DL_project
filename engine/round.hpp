#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace quant {

constexpr int32_t QMIN = -128;
constexpr int32_t QMAX = 127;

// Half to even under the default FP rounding mode (matches numpy.round / torch.round).
inline double round_half_to_even(double x) {
    return std::nearbyint(x);
}

// Matches quantize/rounding.py::quantize_symmetric: the division is done in float64.
inline int8_t quantize_symmetric(float x, double scale) {
    const double qf = round_half_to_even(static_cast<double>(x) / scale);
    if (qf > static_cast<double>(QMAX)) return static_cast<int8_t>(QMAX);
    if (qf < static_cast<double>(QMIN)) return static_cast<int8_t>(QMIN);
    return static_cast<int8_t>(static_cast<int32_t>(qf));
}

inline float dequantize(int8_t q, float scale) {
    return static_cast<float>(q) * scale;
}

}  // namespace quant
