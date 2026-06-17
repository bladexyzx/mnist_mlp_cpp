cmake_minimum_required(VERSION 3.10)
project(perceptrone LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)


add_library(neuralnet STATIC
    src/ActivationFunctions.cpp
    src/DenseLayer.cpp
    src/SoftmaxLayer.cpp
    src/Network.cpp
    src/MnistLoader.cpp
)

target_include_directories(neuralnet PUBLIC include)

add_executable(train src/train_main.cpp)
target_link_libraries(train neuralnet)

add_executable(classify src/classify_main.cpp)
target_link_libraries(classify neuralnet)

enable_testing()

add_executable(test_activation tests/test.cpp)
target_include_directories(test_activation PRIVATE tests/third_party)
target_link_libraries(test_activation neuralnet)

add_test(NAME ActivationTests COMMAND test_activation)
