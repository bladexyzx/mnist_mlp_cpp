/**
@file SoftmaxLayer.cpp
@brief Реализация выходного Softmax-слоя
*/
#include "SoftmaxLayer.h"
#include "ActivationFunctions.h"

#include <random>
#include <cmath>

/// @copydoc SoftmaxLayer::SoftmaxLayer
SoftmaxLayer::SoftmaxLayer(int input_size, int output_size)
    : input_size_(input_size), output_size_(output_size)
{
    std::mt19937 rng(std::random_device{}());
    double stddev = std::sqrt(1.0 / input_size);
    std::normal_distribution<double> dist(0.0, stddev);

    weights_.resize(output_size, Vec(input_size));
    for (int i = 0; i < output_size; ++i) {
        for (int j = 0; j < input_size; ++j) {
            weights_[i][j] = dist(rng);
        }
    }

    biases_.resize(output_size, 0.0);
    grad_weights_.resize(output_size, Vec(input_size, 0.0));
    grad_biases_.resize(output_size, 0.0);
}

/// @copydoc SoftmaxLayer::forward
Vec SoftmaxLayer::forward(const Vec& input) {
    last_input_ = input;

    Vec z(output_size_);
    for (int i = 0; i < output_size_; ++i) {
        double val = biases_[i];
        for (int j = 0; j < input_size_; ++j) {
            val += weights_[i][j] * input[j];
        }
        z[i] = val;
    }

    return Activation::softmax(z);
}

/// @copydoc SoftmaxLayer::backward
Vec SoftmaxLayer::backward(const Vec& grad_output) {
    for (int i = 0; i < output_size_; ++i) {
        for (int j = 0; j < input_size_; ++j) {
            grad_weights_[i][j] += grad_output[i] * last_input_[j];
        }
        grad_biases_[i] += grad_output[i];
    }

    Vec grad_input(input_size_, 0.0);
    for (int j = 0; j < input_size_; ++j) {
        for (int i = 0; i < output_size_; ++i) {
            grad_input[j] += weights_[i][j] * grad_output[i];
        }
    }

    return grad_input;
}

/// @copydoc SoftmaxLayer::apply_gradients
void SoftmaxLayer::apply_gradients(double learning_rate, int batch_size) {
    double scale = learning_rate / batch_size;

    for (int i = 0; i < output_size_; ++i) {
        for (int j = 0; j < input_size_; ++j) {
            weights_[i][j] -= scale * grad_weights_[i][j];
            grad_weights_[i][j] = 0.0;
        }
        biases_[i] -= scale * grad_biases_[i];
        grad_biases_[i] = 0.0;
    }
}
//заимствованный код
/// @copydoc SoftmaxLayer::save
void SoftmaxLayer::save(std::ofstream& out) const {
    int type = get_type();
    out.write(reinterpret_cast<const char*>(&type), sizeof(type));
    out.write(reinterpret_cast<const char*>(&input_size_), sizeof(input_size_));
    out.write(reinterpret_cast<const char*>(&output_size_), sizeof(output_size_));

    for (int i = 0; i < output_size_; ++i) {
        out.write(reinterpret_cast<const char*>(weights_[i].data()),
                  input_size_ * sizeof(double));
    }
    out.write(reinterpret_cast<const char*>(biases_.data()),
              output_size_ * sizeof(double));
}

/// @copydoc SoftmaxLayer::load
void SoftmaxLayer::load(std::ifstream& in) {
    for (int i = 0; i < output_size_; ++i) {
        in.read(reinterpret_cast<char*>(weights_[i].data()),
                input_size_ * sizeof(double));
    }
    in.read(reinterpret_cast<char*>(biases_.data()),
            output_size_ * sizeof(double));
}
//заимствованный код