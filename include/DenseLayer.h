/**
@file DenseLayer.h
@brief Полносвязный (Dense) слой с активацией ReLU
*/
#pragma once

#include "Layer.h"

/**
@brief Полносвязный слой: output = ReLU(W * input + b)

Каждый нейрон связан с каждым входом. Веса инициализируются
методом He initialization для корректной работы с ReLU
*/
class DenseLayer : public Layer {
public:
    /**
    @brief Создаёт полносвязный слой
    @param input_size Количество входов (нейронов предыдущего слоя)
    @param output_size Количество нейронов в этом слое
    */
    DenseLayer(int input_size, int output_size);

    Vec forward(const Vec& input) override;
    Vec backward(const Vec& grad_output) override;
    void apply_gradients(double learning_rate, int batch_size) override;

    void save(std::ofstream& out) const override;
    void load(std::ifstream& in) override;

    int get_type() const override {
         return 0; 
    }
    int get_input_size() const override {
         return input_size_;
    }
    int get_output_size() const override {
     return output_size_;
    }

private:
    int input_size_;
    int output_size_;

    Mat weights_;           ///< Матрица весов [output_size × input_size]
    Vec biases_;            ///< Вектор смещений [output_size]

    Vec last_input_;        ///< Сохранённый вход для backward()
    Vec last_z_;            ///< Значения до активации (W·input + b)

    Mat grad_weights_;      ///< Накопитель градиентов весов
    Vec grad_biases_;       ///< Накопитель градиентов смещений
};
