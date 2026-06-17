//заимствованный код
/**
@file MnistLoader.cpp
@brief Реализация загрузки данных MNIST и PGM-изображений
*/
#include "MnistLoader.h"

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <cstdint>
#include <algorithm>

/**
@brief Читает 32-битное целое в формате big-endian из потока
@param file Входной файловый поток
@return Значение в native byte order
*/
static uint32_t read_uint32_be(std::ifstream& file) {
    uint8_t bytes[4];
    file.read(reinterpret_cast<char*>(bytes), 4);
    return (static_cast<uint32_t>(bytes[0]) << 24) |
           (static_cast<uint32_t>(bytes[1]) << 16) |
           (static_cast<uint32_t>(bytes[2]) << 8)  |
           (static_cast<uint32_t>(bytes[3]));
}

/// @copydoc MnistLoader::load_images
std::vector<Vec> MnistLoader::load_images(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Не удалось открыть файл изображения: " + filename);
    }

    uint32_t magic = read_uint32_be(file);
    if (magic != 2051) {
        throw std::runtime_error("Неверный формат файла MNIST (неправильное магическое число)");
    }

    uint32_t num_images = read_uint32_be(file);
    uint32_t rows = read_uint32_be(file);
    uint32_t cols = read_uint32_be(file);

    std::cout << "Загрузка " << num_images << " изображений ("
              << rows << "x" << cols << ")..." << std::endl;

    int image_size = static_cast<int>(rows * cols);
    std::vector<Vec> images(num_images);

    for (uint32_t i = 0; i < num_images; ++i) {
        images[i].resize(image_size);
        for (int p = 0; p < image_size; ++p) {
            uint8_t pixel;
            file.read(reinterpret_cast<char*>(&pixel), 1);
            images[i][p] = pixel / 255.0;
        }
    }

    return images;
}

/// @copydoc MnistLoader::load_labels
std::vector<int> MnistLoader::load_labels(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Не удалось открыть файл меток: " + filename);
    }

    uint32_t magic = read_uint32_be(file);
    if (magic != 2049) {
        throw std::runtime_error("Неверный формат файла меток MNIST (неправильное магическое число)");
    }

    uint32_t num_labels = read_uint32_be(file);
    std::cout << "Загрузка " << num_labels << " меток..." << std::endl;

    std::vector<int> labels(num_labels);
    for (uint32_t i = 0; i < num_labels; ++i) {
        uint8_t label;
        file.read(reinterpret_cast<char*>(&label), 1);
        labels[i] = label;
    }

    return labels;
}

/// @copydoc MnistLoader::load_pgm_image
Vec MnistLoader::load_pgm_image(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Не удалось открыть файл изображения: " + filename);
    }

    std::string magic;
    file >> magic;
    if (magic != "P5" && magic != "P2") {
        throw std::runtime_error(
            "Неподдерживаемый формат. Ожидается PGM (P2 или P5), получен: " + magic
        );
    }

    char ch;
    file.get(ch);
    while (file.peek() == '#') {
        std::string comment;
        std::getline(file, comment);
    }

    int width, height, max_val;
    file >> width >> height >> max_val;
    file.get(ch);

    std::vector<double> pixels(width * height);

    if (magic == "P5") {
        for (int i = 0; i < width * height; ++i) {
            uint8_t pixel;
            file.read(reinterpret_cast<char*>(&pixel), 1);
            pixels[i] = pixel / static_cast<double>(max_val);
        }
    } else {
        for (int i = 0; i < width * height; ++i) {
            int pixel;
            file >> pixel;
            pixels[i] = pixel / static_cast<double>(max_val);
        }
    }

    if (width == 28 && height == 28) {
        return pixels;
    }

    Vec result(28 * 28);
    for (int y = 0; y < 28; ++y) {
        for (int x = 0; x < 28; ++x) {
            int src_x = x * width / 28;
            int src_y = y * height / 28;
            result[y * 28 + x] = pixels[src_y * width + src_x];
        }
    }

    return result;
}

//заимствованный код
