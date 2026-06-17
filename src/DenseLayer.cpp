/**
@file DenseLayer.cpp
@brief Реализация полносвязного слоя с ReLU
*/
#include "DenseLayer.h"
#include "ActivationFunctions.h"

#include <random>
#include <cmath>

/// @copydoc DenseLayer::DenseLayer
DenseLayer::DenseLayer(int input_size, int output_size)
    : input_size_(input_size), output_size_(output_size)
{
    std::mt19937 rng(std::random_device{}());
    double stddev = std::sqrt(2.0 / input_size);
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

/// @copydoc DenseLayer::forward
Vec DenseLayer::forward(const Vec& input) {
    last_input_ = input;
    last_z_.resize(output_size_);

    Vec output(output_size_);

    for (int i = 0; i < output_size_; ++i) {
        double z = biases_[i];
        for (int j = 0; j < input_size_; ++j) {
            z += weights_[i][j] * input[j];
        }

        last_z_[i] = z;
        output[i] = Activation::relu(z);
    }

    return output;
}

/// @copydoc DenseLayer::backward
Vec DenseLayer::backward(const Vec& grad_output) {
    Vec grad_z(output_size_);
    for (int i = 0; i < output_size_; ++i) {
        grad_z[i] = grad_output[i] * Activation::relu_derivative(last_z_[i]);
    }

    for (int i = 0; i < output_size_; ++i) {
        for (int j = 0; j < input_size_; ++j) {
            grad_weights_[i][j] += grad_z[i] * last_input_[j];
        }
        grad_biases_[i] += grad_z[i];
    }

    Vec grad_input(input_size_, 0.0);
    for (int j = 0; j < input_size_; ++j) {
        for (int i = 0; i < output_size_; ++i) {
            grad_input[j] += weights_[i][j] * grad_z[i];
        }
    }

    return grad_input;
}

/// @copydoc DenseLayer::apply_gradients
void DenseLayer::apply_gradients(double learning_rate, int batch_size) {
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
/// @copydoc DenseLayer::save
void DenseLayer::save(std::ofstream& out) const {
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

/// @copydoc DenseLayer::load
void DenseLayer::load(std::ifstream& in) {
    for (int i = 0; i < output_size_; ++i) {
        in.read(reinterpret_cast<char*>(weights_[i].data()),
                input_size_ * sizeof(double));
    }
    in.read(reinterpret_cast<char*>(biases_.data()),
            output_size_ * sizeof(double));
}
//заимствованный код