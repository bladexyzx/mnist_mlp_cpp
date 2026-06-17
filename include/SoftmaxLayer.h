/**
@file SoftmaxLayer.h
@brief Выходной слой с активацией Softmax
*/
#pragma once

#include "Layer.h"

/**
@brief Выходной слой: output = softmax(W · input + b)

Ставится последним в сети. Превращает логиты в вероятности
для каждого класса. При использовании с Cross-Entropy loss
градиент упрощается до (output − target)
*/
class SoftmaxLayer : public Layer {
public:
    /**
    @brief Создаёт Softmax-слой
    @param input_size Количество входов
    @param output_size Количество выходных классов
    */
    SoftmaxLayer(int input_size, int output_size);

    Vec forward(const Vec& input) override;
    Vec backward(const Vec& grad_output) override;
    void apply_gradients(double learning_rate, int batch_size) override;

    void save(std::ofstream& out) const override;
    void load(std::ifstream& in) override;

    int get_type() const override { return 1; }
    int get_input_size() const override { return input_size_; }
    int get_output_size() const override { return output_size_; }

private:
    int input_size_;
    int output_size_;

    Mat weights_;           ///< Матрица весов
    Vec biases_;            ///< Вектор смещений

    Vec last_input_;        ///< Сохранённый вход для backward()

    Mat grad_weights_;      ///< Накопитель градиентов весов
    Vec grad_biases_;       ///< Накопитель градиентов смещений
};
