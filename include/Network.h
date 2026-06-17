/**
@file Network.h
@brief Нейронная сеть — главный класс проекта
*/
#pragma once

#include "Layer.h"
#include "Types.h"

#include <vector>
#include <string>
#include <memory>

/**
@brief Нейронная сеть: собирает слои в цепочку, обучает и предсказывает
*/
class Network {
public:
    Network() = default;

    /**
    @brief Добавляет слой в конец сети
    @param layer Слой (владение передаётся через std::move)
    */
    void add_layer(std::unique_ptr<Layer> layer);

    /**
    @brief Прямой проход: прогоняет вход через все слои
    @param input Входной вектор (для MNIST — 784 значения)
    @return Вектор вероятностей (для классификации — 10 чисел)
    */
    Vec predict(const Vec& input);

    /**
    @brief Обучает сеть методом mini-batch SGD
    @param images Обучающие изображения
    @param labels Метки классов (0–9)
    @param epochs Количество эпох
    @param batch_size Размер мини-батча
    @param learning_rate Скорость обучения
    */
    void train(const std::vector<Vec>& images,
               const std::vector<int>& labels,
               int epochs, int batch_size, double learning_rate);

    /**
    @brief Вычисляет accuracy (% правильных ответов) на данных
    @param images Изображения для проверки
    @param labels Правильные метки
    @return Accuracy в процентах (0–100)
    */
    double evaluate(const std::vector<Vec>& images,
                    const std::vector<int>& labels);

    /**
    @brief Сохраняет сеть в бинарный файл
    @param filename Путь к файлу
    */
    void save(const std::string& filename) const;

    /**
    @brief Загружает сеть из бинарного файла
    @param filename Путь к файлу
    */
    void load(const std::string& filename);

private:
    std::vector<std::unique_ptr<Layer>> layers_; ///< Слои сети
};
