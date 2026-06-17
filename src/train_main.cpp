/**
  @file train_main.cpp
  @brief Точка входа для обучения нейросети на MNIST.
 */
#include "Network.h"
#include "DenseLayer.h"
#include "SoftmaxLayer.h"
#include "MnistLoader.h"

#include <iostream>
#include <string>
#include <vector>
#include <sstream>
#include <memory>

std::vector<int> parse_layers(const std::string& str) {
    std::vector<int> sizes;
    std::stringstream ss(str);
    std::string token;
    while (std::getline(ss, token, ',')) {
        sizes.push_back(std::stoi(token));
    }
    return sizes;
}

void print_usage    () {
    std::cout
        << "Использование: train [параметры]\n"
        << "\n"
        << "Параметры:\n"
        << "  --data <путь>        Путь к каталогу с данными MNIST (по умолчанию: ./data)\n"
        << "  --epochs <n>         Количество эпох обучения (по умолчанию: 5)\n"
        << "  --batch-size <n>     Размер мини-батча (по умолчанию: 32)\n"
        << "  --lr <скорость>      Скорость обучения (по умолчанию: 0.1)\n"
        << "  --layers <размеры>   Размеры слоёв через запятую (по умолчанию: 784,128,64,10)\n"
        << "  --output <файл>      Файл для сохранения обученной сети (по умолчанию: network.bin)\n"
        << "\n"
        << "Пример:\n"
        << "  ./train --data ./data --epochs 10 --batch-size 64 --layers 784,256,128,10\n"
        << std::endl;
}

int main(int argc, char* argv[]) {
    std::string data_path = "./data";
    int epochs = 5;
    int batch_size = 32;    
    double learning_rate = 0.1;
    std::string layer_str = "784,128,64,10";
    std::string output_file = "network.bin";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];

        if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        } else if (arg == "--data" && i + 1 < argc) {
            data_path = argv[++i];
        } else if (arg == "--epochs" && i + 1 < argc) {
            epochs = std::stoi(argv[++i]);
        } else if (arg == "--batch-size" && i + 1 < argc) {
            batch_size = std::stoi(argv[++i]);
        } else if (arg == "--lr" && i + 1 < argc) {
            learning_rate = std::stod(argv[++i]);
        } else if (arg == "--layers" && i + 1 < argc) {
            layer_str = argv[++i];
        } else if (arg == "--output" && i + 1 < argc) {
            output_file = argv[++i];
        } else {
            std::cerr << "Неизвестный аргумент: " << arg << std::endl;
            print_usage();
            return 1;
        }
    }

    std::cout << " Обучение нейросети " << std::endl;
    std::cout << "Данные:            " << data_path << std::endl;
    std::cout << "Эпохи:             " << epochs << std::endl;
    std::cout << "Размер батча:      " << batch_size << std::endl;
    std::cout << "Скорость обучения: " << learning_rate << std::endl;
    std::cout << "Слои:              " << layer_str << std::endl;

    try {
        std::cout << "Загрузка обучающих данных" << std::endl;
        auto train_images = MnistLoader::load_images(
            data_path + "/train-images-idx3-ubyte");
        auto train_labels = MnistLoader::load_labels(
            data_path + "/train-labels-idx1-ubyte");

        std::cout << "Загрузка тестовых данных" << std::endl;
        auto test_images = MnistLoader::load_images(
            data_path + "/t10k-images-idx3-ubyte");
        auto test_labels = MnistLoader::load_labels(
            data_path + "/t10k-labels-idx1-ubyte");

        std::vector<int> layer_sizes = parse_layers(layer_str);

        if (layer_sizes.size() < 2) {
            std::cerr << "Ошибка: нужно минимум 2 размера слоёв (вход и выход)"
                      << std::endl;
            return 1;
        }

        if (layer_sizes.front() != 784) {
            std::cerr << "Предупреждение: первый слой должен быть 784 (28x28 пикселей), "
                      << "указано " << layer_sizes.front() << std::endl;
        }

        if (layer_sizes.back() != 10) {
            std::cerr << "Предупреждение: последний слой должен быть 10 (цифры 0-9), "
                      << "указано " << layer_sizes.back() << std::endl;
        }

        Network net;

        for (size_t i = 0; i + 1 < layer_sizes.size(); ++i) {
            if (i + 2 < layer_sizes.size()) {
                net.add_layer(
                    std::make_unique<DenseLayer>(layer_sizes[i], layer_sizes[i + 1]));
            } else {
                net.add_layer(
                    std::make_unique<SoftmaxLayer>(layer_sizes[i], layer_sizes[i + 1]));
            }
        }

        std::cout << "Архитектура сети:" << std::endl;
        for (size_t i = 0; i < layer_sizes.size(); ++i) {
            std::cout << "  [" << i << "] " << layer_sizes[i] << " нейронов";
            if (i == 0) {
                std::cout << " (вход)";
            } else if (i == layer_sizes.size() - 1) {
                std::cout << " (softmax, выход)";
            } else {
                std::cout << " (dense + ReLU)";
            }
            std::cout << std::endl;
        }
        std::cout << std::endl;

        std::cout << "Обучение началось..." << std::endl;
        std::cout << "---" << std::endl;
        net.train(train_images, train_labels, epochs, batch_size, learning_rate);
        std::cout << "---" << std::endl;

        double test_accuracy = net.evaluate(test_images, test_labels);
        std::cout << "\nТочность на тесте: " << test_accuracy << "%" << std::endl;

        std::cout << "\nСохранить сеть? (y/n): ";
        std::string answer;
        std::getline(std::cin, answer);

        if (answer == "y" || answer == "Y" || answer == "yes" || answer == "д" || answer == "Д" || answer == "да") {
            net.save(output_file);
        } else {
            std::cout << "Сеть не сохранена." << std::endl;
        }

    } catch (const std::exception& e) {
        std::cerr << "Ошибка: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
