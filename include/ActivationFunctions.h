/**
@file ActivationFunctions.h
@brief Функции активации для нейронной сети
*/
#pragma once

#include "Types.h"

/// Функции активации
namespace Activation {

/**
@brief Rectified Linear Unit: max(0, x)
@param x Входное значение
@return x, если x > 0, иначе 0
*/
double relu(double x);

/**
@brief Производная ReLU (субградиент в нуле = 0)
@param x Входное значение (до активации)
@return 1.0, если x > 0, иначе 0.0
*/
double relu_derivative(double x);

/**
@brief Softmax — преобразует вектор логитов в вероятности

Использует сдвиг на max для числовой стабильности

@param z Вектор входных значений (логитов)
@return Вектор вероятностей, сумма элементов = 1
*/
Vec softmax(const Vec& z);

} 