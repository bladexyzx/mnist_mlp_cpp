#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"
#include "ActivationFunctions.h"
#include "DenseLayer.h"
#include "SoftmaxLayer.h"
#include "Network.h"
#include "MnistLoader.h"

#include <cmath>
#include <numeric>
#include <fstream>
#include <cstdio>


TEST_CASE("relu: положительные числа проходят без изменений") {
    CHECK(Activation::relu(3.0)  == 3.0);
    CHECK(Activation::relu(0.5)  == 0.5);
    CHECK(Activation::relu(100.0) == 100.0);
}

TEST_CASE("relu: отрицательные числа обнуляются") {
    CHECK(Activation::relu(-1.0)  == 0.0);
    CHECK(Activation::relu(-0.5)  == 0.0);
    CHECK(Activation::relu(-100.0) == 0.0);
}

TEST_CASE("relu: ноль возвращает ноль") {
    CHECK(Activation::relu(0.0) == 0.0);
}


TEST_CASE("relu_derivative: положительный вход -> 1") {
    CHECK(Activation::relu_derivative(1.0)  == 1.0);
    CHECK(Activation::relu_derivative(0.01) == 1.0);
    CHECK(Activation::relu_derivative(42.0) == 1.0);
}

TEST_CASE("relu_derivative: отрицательный вход -> 0") {
    CHECK(Activation::relu_derivative(-1.0)   == 0.0);
    CHECK(Activation::relu_derivative(-0.01)  == 0.0);
    CHECK(Activation::relu_derivative(-100.0) == 0.0);
}

TEST_CASE("субградиент (неифференцируемая relu_derivative) в точке ноль") {
    CHECK(Activation::relu_derivative(0.0) == 0.0);
}


TEST_CASE("softmax: сумма вероятностей равна 1") {
    Vec input = {1.0, 2.0, 3.0};
    Vec out = Activation::softmax(input);

    double sum = std::accumulate(out.begin(), out.end(), 0.0);
    CHECK(sum == doctest::Approx(1.0).epsilon(1e-9));
}

TEST_CASE("softmax: все элементы неотрицательны") {
    Vec input = {-10.0, 0.0, 10.0};
    Vec out = Activation::softmax(input);

    for (auto v : out) {
        CHECK(v >= 0.0);
    }
}

TEST_CASE("softmax: максимальный вход получает максимальную вероятность") {
    Vec input = {1.0, 5.0, 2.0};
    Vec out = Activation::softmax(input);

    CHECK(out[1] > out[0]);
    CHECK(out[1] > out[2]);
}

TEST_CASE("softmax: одинаковые входы -> равные вероятности") {
    Vec input = {3.0, 3.0, 3.0};
    Vec out = Activation::softmax(input);

    double expected = 1.0 / 3.0;
    for (auto v : out) {
        CHECK(v == doctest::Approx(expected).epsilon(1e-9));
    }
}

TEST_CASE("softmax: не вылезло за предел double") {
    Vec input = {1000.0, 1001.0, 1002.0, 1000000.0};
    Vec out = Activation::softmax(input);

    for (auto v : out) {
        CHECK(!std::isnan(v));
        CHECK(!std::isinf(v));
    }

    double sum = std::accumulate(out.begin(), out.end(), 0.0);
    CHECK(sum == doctest::Approx(1.0).epsilon(1e-9));
}

TEST_CASE("softmax: вектор из одного элемента -> 1.0") {
    Vec input = {42.0};
    Vec out = Activation::softmax(input);

    CHECK(out.size() == 1);
    CHECK(out[0] == doctest::Approx(1.0).epsilon(1e-12));
}


TEST_CASE("DenseLayer: конструктор задаёт правильные размеры") {
    DenseLayer layer(10, 5);

    CHECK(layer.get_input_size()  == 10);
    CHECK(layer.get_output_size() == 5);
    CHECK(layer.get_type()        == 0);
}

TEST_CASE("DenseLayer: forward возвращает вектор правильного размера") {
    DenseLayer layer(4, 3);
    Vec input = {1.0, 2.0, 3.0, 4.0};

    Vec output = layer.forward(input);

    CHECK(output.size() == 3);
}

TEST_CASE("DenseLayer: все выходы forward >= 0 (свойство ReLU)") {
    DenseLayer layer(5, 4);
    Vec input = {-1.0, 2.0, -3.0, 4.0, -5.0};

    Vec output = layer.forward(input);

    for (auto v : output) {
        CHECK(v >= 0.0);
    }
}

TEST_CASE("DenseLayer: backward возвращает градиент размера input_size") {
    DenseLayer layer(4, 3);
    Vec input = {1.0, 2.0, 3.0, 4.0};

    layer.forward(input);

    Vec grad_output = {0.1, 0.2, 0.3};
    Vec grad_input = layer.backward(grad_output);

    CHECK(grad_input.size() == 4);
}

TEST_CASE("SoftmaxLayer: конструктор задаёт правильные размеры") {
    SoftmaxLayer layer(8, 3);

    CHECK(layer.get_input_size()  == 8);
    CHECK(layer.get_output_size() == 3);
    CHECK(layer.get_type()        == 1);
}

TEST_CASE("SoftmaxLayer: forward возвращает вектор правильного размера") {
    SoftmaxLayer layer(4, 3);
    Vec input = {1.0, 2.0, 3.0, 4.0};

    Vec output = layer.forward(input);

    CHECK(output.size() == 3);
}


TEST_CASE("Network: predict возвращает вектор правильного размера") {
    Network net;
    net.add_layer(std::make_unique<DenseLayer>(4, 3));
    net.add_layer(std::make_unique<SoftmaxLayer>(3, 2));

    Vec input = {1.0, 2.0, 3.0, 4.0};
    Vec output = net.predict(input);

    CHECK(output.size() == 2);
}

TEST_CASE("Network: predict — сумма вероятностей == 1") {
    Network net;
    net.add_layer(std::make_unique<DenseLayer>(4, 8));
    net.add_layer(std::make_unique<SoftmaxLayer>(8, 3));

    Vec input = {0.5, -0.3, 1.2, 0.0};
    Vec output = net.predict(input);

    double sum = std::accumulate(output.begin(), output.end(), 0.0);
    CHECK(sum == doctest::Approx(1.0).epsilon(1e-9));
}

TEST_CASE("Network: predict — все вероятности >= 0") {
    Network net;
    net.add_layer(std::make_unique<DenseLayer>(3, 5));
    net.add_layer(std::make_unique<SoftmaxLayer>(5, 4));

    Vec input = {-10.0, 0.0, 10.0};
    Vec output = net.predict(input);

    for (auto v : output) {
        CHECK(v >= 0.0);
    }
}

TEST_CASE("Network: predict не содержит NaN/Inf") {
    Network net;
    net.add_layer(std::make_unique<DenseLayer>(5, 10));
    net.add_layer(std::make_unique<SoftmaxLayer>(10, 3));

    Vec input = {100.0, -100.0, 0.0, 50.0, -50.0};
    Vec output = net.predict(input);

    for (auto v : output) {
        CHECK(!std::isnan(v));
        CHECK(!std::isinf(v));
    }
}

TEST_CASE("Network: пустая сеть — predict возвращает сам вход") {
    Network net;

    Vec input = {1.0, 2.0, 3.0};
    Vec output = net.predict(input);

    REQUIRE(output.size() == input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        CHECK(output[i] == input[i]);
    }
}


TEST_CASE("MnistLoader: load_images — несуществующий файл") {
    CHECK_THROWS_AS(
        MnistLoader::load_images("несуществующий_файл"),
        std::runtime_error
    );
}

TEST_CASE("MnistLoader: load_labels — несуществующий файл") {
    CHECK_THROWS_AS(
        MnistLoader::load_labels("несуществующий_файл"),
        std::runtime_error
    );
}

TEST_CASE("MnistLoader: load_pgm_image — несуществующий файл") {
    CHECK_THROWS_AS(
        MnistLoader::load_pgm_image("несуществующий_файл"),
        std::runtime_error
    );
}

