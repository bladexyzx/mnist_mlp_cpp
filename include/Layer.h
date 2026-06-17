/**
@file Layer.h
@brief Абстрактный базовый класс для всех слоёв нейросети
*/
#pragma once

#include "Types.h"
#include <fstream>

/**
@brief Базовый (абстрактный) класс слоя

Определяет интерфейс, который обязан реализовать каждый слой
(DenseLayer, SoftmaxLayer). Позволяет Network работать
с любым слоем через указатель Layer*
*/
class Layer {
public:
    virtual ~Layer() = default;

    /**
    @brief Прямой проход: вычисляет выход слоя
    @param input Входной вектор
    @return Выходной вектор
    */
    virtual Vec forward(const Vec& input) = 0;

    /**
    @brief Обратный проход: вычисляет и накапливает градиенты
    @param grad_output Градиент ошибки от следующего слоя
    @return Градиент ошибки для предыдущего слоя
    */
    virtual Vec backward(const Vec& grad_output) = 0;

    /**
    @brief Применяет накопленные градиенты (SGD) и обнуляет накопители
    @param learning_rate Скорость обучения
    @param batch_size Размер батча (для усреднения)
    */
    virtual void apply_gradients(double learning_rate, int batch_size) = 0;

    /**
    @brief Сериализует веса слоя в бинарный поток
    @param out Выходной файловый поток
    */
    virtual void save(std::ofstream& out) const = 0;

    /**
    @brief Загружает веса слоя из бинарного потока
    @param in Входной файловый поток
    */
    virtual void load(std::ifstream& in) = 0;

    /**
    @brief Возвращает числовой идентификатор типа слоя
    @return 0 — Dense, 1 — Softmax
    */
    virtual int get_type() const = 0;

    /// @brief Количество входов слоя
    virtual int get_input_size() const = 0;

    /// @brief Количество выходов слоя
    virtual int get_output_size() const = 0;
};
