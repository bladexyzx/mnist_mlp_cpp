/**
@file ActivationFunctions.cpp
@brief Реализация функций активации (ReLU, Softmax)
*/
#include "ActivationFunctions.h"

#include <cmath>
#include <algorithm>

namespace Activation {

/// @copydoc Activation::relu
double relu(double x) {
    return std::max(0.0, x);
}

/// @copydoc Activation::relu_derivative
double relu_derivative(double x) {
    return x > 0.0 ? 1.0 : 0.0;
}

/// @copydoc Activation::softmax
    Vec softmax(const Vec& z) {
    Vec result(z.size());

    double max_val = *std::max_element(z.begin(), z.end());

    double sum = 0.0;
    for (size_t i = 0; i < z.size(); ++i) {
        result[i] = std::exp(z[i] - max_val);
        sum += result[i];
    }
    // вероятности не поменяются, если из всех z_i вычесть одну и ту же константу
    for (size_t i = 0; i < result.size(); ++i) {
        result[i] /= sum;
    }

    return result;
}

} // namespace Activation
