/**
@file MnistLoader.h
@brief Загрузчик данных MNIST и PGM-изображений
*/
#pragma once

#include "Types.h"

#include <vector>
#include <string>

/// Загрузка данных MNIST и утилиты для изображений
namespace MnistLoader {

/**
@brief Загружает изображения из файла формата MNIST (idx)
@param filename Путь к файлу (например, train-images-idx3-ubyte)
@return Вектор изображений, каждое — Vec из 784 значений [0.0, 1.0]
*/
std::vector<Vec> load_images(const std::string& filename);

/**
@brief Загружает метки из файла формата MNIST (idx)
@param filename Путь к файлу (например, train-labels-idx1-ubyte)
@return Вектор меток (0–9)
*/
std::vector<int> load_labels(const std::string& filename);

/**
@brief Загружает изображение из PGM-файла (P2 или P5)

Масштабирует до 28×28 методом ближайшего соседа при необходимости

@param filename Путь к PGM-файлу
@return Vec из 784 нормализованных значений [0.0, 1.0]
*/
Vec load_pgm_image(const std::string& filename);

} // namespace MnistLoader
