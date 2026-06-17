/**
@file Types.h
@brief Алиасы типов для всей нейросети
*/
#pragma once

#include <vector>

/// Вектор вещественных чисел (входы, выходы, смещения, градиенты)
using Vec = std::vector<double>;

/// Матрица (вектор векторов): веса слоя, градиенты весов
using Mat = std::vector<Vec>;
