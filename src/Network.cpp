/**
@file Network.cpp
@brief Реализация нейронной сети (обучение, предсказание, сериализация)
*/
#include "Network.h"
#include "DenseLayer.h"
#include "SoftmaxLayer.h"

#include <iostream>
#include <fstream>
#include <algorithm>
#include <numeric>
#include <random>
#include <cmath>

/// @copydoc Network::add_layer
void Network::add_layer(std::unique_ptr<Layer> layer) {
    layers_.push_back(std::move(layer));
}

/// @copydoc Network::predict
Vec Network::predict(const Vec& input) {
    Vec current = input;
    for (auto& layer : layers_) {
        current = layer->forward(current);
    }
    return current;
}

/// @copydoc Network::train
void Network::train(const std::vector<Vec>& images,
                    const std::vector<int>& labels,
                    int epochs, int batch_size, double learning_rate) {

    int n = static_cast<int>(images.size());

    std::vector<int> indices(n);
    std::iota(indices.begin(), indices.end(), 0);

    std::mt19937 rng(42); 

    for (int epoch = 0; epoch < epochs; ++epoch) {
        std::shuffle(indices.begin(), indices.end(), rng);

        double total_loss = 0.0;
        int correct = 0;

        for (int batch_start = 0; batch_start < n; batch_start += batch_size) {
            int batch_end = std::min(batch_start + batch_size, n);
            int current_batch_size = batch_end - batch_start;

            for (int b = batch_start; b < batch_end; ++b) {
                int idx = indices[b];

                Vec output = predict(images[idx]);

                int label = labels[idx];
                double prob = std::max(output[label], 1e-10);
                total_loss += -std::log(prob);

                int predicted = static_cast<int>(
                    std::max_element(output.begin(), output.end()) - output.begin()
                );
                if (predicted == label) {
                    ++correct;
                }

                Vec grad(output.size());
                for (size_t i = 0; i < output.size(); ++i) {
                    grad[i] = output[i];
                }
                grad[label] -= 1.0;

                for (int l = static_cast<int>(layers_.size()) - 1; l >= 0; --l) {
                    grad = layers_[l]->backward(grad);
                }
            }

            for (auto& layer : layers_) {
                layer->apply_gradients(learning_rate, current_batch_size);
            }
        }

        double avg_loss = total_loss / n;
        double accuracy = 100.0 * correct / n;
        std::cout << "Эпоха " << (epoch + 1) << "/" << epochs
                  << "  потери: " << avg_loss
                  << "  точность: " << accuracy << "%"
                  << std::endl;
    }
}

/// @copydoc Network::evaluate
double Network::evaluate(const std::vector<Vec>& images,
                         const std::vector<int>& labels) {
    int correct = 0;
    for (size_t i = 0; i < images.size(); ++i) {
        Vec output = predict(images[i]);
        int predicted = static_cast<int>(
            std::max_element(output.begin(), output.end()) - output.begin()
        );
        if (predicted == labels[i]) {
            ++correct;
        }
    }
    return 100.0 * correct / images.size();
}
//заимствованный код

/// @copydoc Network::save
void Network::save(const std::string& filename) const {
    std::ofstream out(filename, std::ios::binary);
    if (!out) {
        std::cerr << "Ошибка: не удалось открыть файл для записи: " << filename << std::endl;
        return;
    }

    int num_layers = static_cast<int>(layers_.size());
    out.write(reinterpret_cast<const char*>(&num_layers), sizeof(num_layers));

    for (const auto& layer : layers_) {
        layer->save(out);
    }

    std::cout << "Сеть сохранена в " << filename << std::endl;
}
/// @copydoc Network::load
void Network::load(const std::string& filename) {
    std::ifstream in(filename, std::ios::binary);
    if (!in) {
        std::cerr << "Ошибка: не удалось открыть файл для чтения: " << filename << std::endl;
        return;
    }   

    int num_layers;
    in.read(reinterpret_cast<char*>(&num_layers), sizeof(num_layers));

    layers_.clear();

    for (int l = 0; l < num_layers; ++l) {
        int type, input_size, output_size;
        in.read(reinterpret_cast<char*>(&type), sizeof(type));
        in.read(reinterpret_cast<char*>(&input_size), sizeof(input_size));
        in.read(reinterpret_cast<char*>(&output_size), sizeof(output_size));

        std::unique_ptr<Layer> layer;
        if (type == 0) {
            layer = std::make_unique<DenseLayer>(input_size, output_size);
        } else if (type == 1) {
            layer = std::make_unique<SoftmaxLayer>(input_size, output_size);
        }

        layer->load(in);
        layers_.push_back(std::move(layer));
    }

    std::cout << "Сеть загружена из " << filename
              << " (" << num_layers << " слоёв)" << std::endl;
}
//заимствованный код
