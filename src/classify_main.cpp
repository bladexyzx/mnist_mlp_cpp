/**
@file classify_main.cpp
@brief Точка входа для классификации цифр из PGM-изображений
*/
#include "Network.h"
#include "MnistLoader.h"

#include <iostream>
#include <string>
#include <algorithm>
#include <iomanip>

void print_usage() {
    std::cout
        << "Использование: classify --model <файл> --image <файл>\n"
        << "\n"
        << "Параметры:\n"
        << "  --model <файл>   Путь к файлу обученной сети\n"
        << "  --image <файл>   Путь к PGM-изображению \n"
        << "\n"
        << "Загружает обученную сеть, классифицирует изображение\n"
        << "и выводит предсказанную цифру (0-9) с вероятностями.\n"
        << std::endl;
}

int main(int argc, char* argv[]) {
    std::string model_file;
    std::string image_file;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];

        if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        } else if (arg == "--model" && i + 1 < argc) {
            model_file = argv[++i];
        } else if (arg == "--image" && i + 1 < argc) {
            image_file = argv[++i];
        } else {
            std::cerr << "Неизвестный аргумент: " << arg << std::endl;
            print_usage();
            return 1;
        }
    }

    if (model_file.empty() || image_file.empty()) {
        std::cerr << "Ошибка: необходимо указать --model и --image" << std::endl;
        print_usage();
        return 1;
    }

    try {
        Network net;
        net.load(model_file);

        Vec image = MnistLoader::load_pgm_image(image_file);

        Vec output = net.predict(image);

        int predicted = static_cast<int>(
            std::max_element(output.begin(), output.end()) - output.begin()
        );

        std::cout << "\nПредсказанная цифра: " << predicted << std::endl;
        std::cout << std::endl;

        std::cout << "Вероятности:" << std::endl;
        for (int i = 0; i < static_cast<int>(output.size()); ++i) {
            double pct = output[i] * 100;
            std::cout << "  " << i << ": "
                      << std::fixed << std::setprecision(2)
                      << std::setw(6) << pct << "%";
            if (i == predicted) std::cout << "  <-- предсказание";
            std::cout << std::endl;
        }

    } catch (const std::exception& e) {
        std::cerr << "Ошибка: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
