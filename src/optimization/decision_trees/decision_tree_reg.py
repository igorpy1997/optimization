import numpy as np
import pandas as pd
from collections import Counter
import math

class Node:
    """Класс для узла дерева регрессии"""
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature      # Признак для разбиения
        self.threshold = threshold  # Порог для разбиения
        self.left = left           # Левый дочерний узел
        self.right = right         # Правый дочерний узел
        self.value = value         # Среднее значение для листового узла

class RegressionTreeDetailed:
    def __init__(self,
                 max_depth=100,
                 min_samples_split=2,
                 min_samples_leaf=1,
                 min_variance_reduction=0.0):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_variance_reduction = min_variance_reduction
        self.root = None
        self.feature_names = None

    def variance(self, y):
        """Вычисляем дисперсию (разброс значений)"""
        print(f"\n📊 ВЫЧИСЛЯЕМ ДИСПЕРСИЮ:")
        print(f"   Значения: {sorted(y)}")
        print(f"   Количество: {len(y)}")

        if len(y) <= 1:
            print(f"   📊 ДИСПЕРСИЯ: 0.000 (один элемент или пустая группа)")
            return 0

        mean_value = np.mean(y)
        variance_value = np.var(y)

        print(f"   Среднее: {mean_value:.3f}")
        print(f"   Формула дисперсии: среднее((значение - среднее)²)")

        # Показываем вклад каждого элемента
        contributions = []
        for val in y[:5]:  # Показываем только первые 5 для краткости
            contrib = (val - mean_value) ** 2
            contributions.append(contrib)
            print(f"     ({val:.1f} - {mean_value:.3f})² = {contrib:.3f}")

        if len(y) > 5:
            print(f"     ... и еще {len(y)-5} элементов")

        print(f"   📊 ДИСПЕРСИЯ: {variance_value:.3f}")

        if variance_value < 10:
            print(f"   🎯 ОТЛИЧНАЯ ОДНОРОДНОСТЬ! Значения очень похожие")
        elif variance_value < 100:
            print(f"   😐 Средняя однородность")
        else:
            print(f"   😵 ВЫСОКИЙ РАЗБРОС! Значения сильно различаются")

        return variance_value

    def mse(self, y):
        """Вычисляем среднеквадратичную ошибку"""
        if len(y) <= 1:
            return 0
        mean_value = np.mean(y)
        return np.mean((y - mean_value) ** 2)

    def explain_threshold(self, X, y, feature, threshold):
        """Объясняем что такое порог и как он работает"""
        print(f"\n{'='*80}")
        print(f"🔍 ЧТО ТАКОЕ ПОРОГ {threshold:.1f} ДЛЯ ПРИЗНАКА {feature}")
        print(f"{'='*80}")

        feature_values = X[:, feature]
        target_values = y

        left_indices = feature_values <= threshold
        right_indices = ~left_indices

        print(f"📊 Все значения признака {feature}: {sorted(set(feature_values))}")
        print(f"🔪 ПОРОГ = {threshold:.1f}")
        print(f"")
        print(f"Правило разбиения: если признак_{feature} <= {threshold:.1f}, то идем ВЛЕВО, иначе ВПРАВО")
        print(f"")

        print(f"🔻 ЛЕВАЯ ГРУППА (признак_{feature} <= {threshold:.1f}):")
        left_features = feature_values[left_indices]
        left_targets = target_values[left_indices]
        if len(left_features) > 0:
            print(f"   Значения признака: {sorted(left_features)}")
            print(f"   Целевые значения: {sorted(left_targets)}")
            print(f"   Количество: {len(left_targets)} образцов")
            print(f"   Среднее целевое значение: {np.mean(left_targets):.3f}")
        else:
            print(f"   ПУСТАЯ ГРУППА!")

        print(f"")
        print(f"🔺 ПРАВАЯ ГРУППА (признак_{feature} > {threshold:.1f}):")
        right_features = feature_values[right_indices]
        right_targets = target_values[right_indices]
        if len(right_features) > 0:
            print(f"   Значения признака: {sorted(right_features)}")
            print(f"   Целевые значения: {sorted(right_targets)}")
            print(f"   Количество: {len(right_targets)} образцов")
            print(f"   Среднее целевое значение: {np.mean(right_targets):.3f}")
        else:
            print(f"   ПУСТАЯ ГРУППА!")

        print(f"{'='*80}")
        return left_indices, right_indices

    def variance_reduction(self, X, y, feature, threshold):
        """Вычисляем уменьшение дисперсии для конкретного разбиения"""
        print(f"\n🎯 ПРОВЕРЯЕМ РАЗБИЕНИЕ:")
        print(f"   Признак: {feature}")
        if self.feature_names:
            print(f"   ({self.feature_names[feature]})")
        print(f"   Порог: {threshold:.1f}")

        # Объясняем порог
        left_indices, right_indices = self.explain_threshold(X, y, feature, threshold)

        # Дисперсия до разбиения
        print(f"\n📊 ДИСПЕРСИЯ ДО РАЗБИЕНИЯ:")
        parent_variance = self.variance(y)

        left_y = y[left_indices]
        right_y = y[right_indices]

        # Проверяем минимальное количество в листьях
        if len(left_y) < self.min_samples_leaf or len(right_y) < self.min_samples_leaf:
            print(f"\n⚠️  РАЗБИЕНИЕ НАРУШАЕТ УСЛОВИЕ min_samples_leaf ({self.min_samples_leaf})")
            print(f"   Левая группа: {len(left_y)}, Правая группа: {len(right_y)}")
            return 0

        print(f"\n📊 ДИСПЕРСИЯ ЛЕВОЙ ГРУППЫ ({len(left_y)} образцов):")
        if len(left_y) == 0:
            print(f"   ⚠️  ГРУППА ПУСТАЯ!")
            return 0
        left_variance = self.variance(left_y)

        print(f"\n📊 ДИСПЕРСИЯ ПРАВОЙ ГРУППЫ ({len(right_y)} образцов):")
        if len(right_y) == 0:
            print(f"   ⚠️  ГРУППА ПУСТАЯ!")
            return 0
        right_variance = self.variance(right_y)

        # Взвешенная дисперсия
        total = len(y)
        left_weight = len(left_y) / total
        right_weight = len(right_y) / total
        weighted_variance = left_weight * left_variance + right_weight * right_variance

        print(f"\n🧮 ВЫЧИСЛЯЕМ УМЕНЬШЕНИЕ ДИСПЕРСИИ:")
        print(f"   Вес левой группы: {len(left_y)}/{total} = {left_weight:.3f}")
        print(f"   Вес правой группы: {len(right_y)}/{total} = {right_weight:.3f}")
        print(f"   Взвешенная дисперсия = {left_weight:.3f}*{left_variance:.3f} + {right_weight:.3f}*{right_variance:.3f} = {weighted_variance:.3f}")

        # Уменьшение дисперсии
        reduction = parent_variance - weighted_variance
        print(f"   📈 УМЕНЬШЕНИЕ ДИСПЕРСИИ = {parent_variance:.3f} - {weighted_variance:.3f} = {reduction:.3f}")

        # Процентное уменьшение
        if parent_variance > 0:
            percent_reduction = (reduction / parent_variance) * 100
            print(f"   📊 Процентное уменьшение: {percent_reduction:.1f}%")

        if reduction > parent_variance * 0.8:
            print(f"   🔥 ОТЛИЧНОЕ разбиение! Дисперсия сильно уменьшилась")
        elif reduction > parent_variance * 0.3:
            print(f"   👍 Хорошее разбиение")
        elif reduction > 0:
            print(f"   😐 Среднее разбиение")
        else:
            print(f"   👎 Плохое разбиение (дисперсия не уменьшилась)")

        return reduction

    def best_split(self, X, y):
        """Находим лучшее разбиение"""
        print(f"\n{'🔍'*20}")
        print(f"🔍 ИЩЕМ ЛУЧШЕЕ РАЗБИЕНИЕ ДЛЯ {len(y)} ОБРАЗЦОВ")
        print(f"{'🔍'*20}")

        best_reduction = 0
        best_feature = None
        best_threshold = None

        n_features = X.shape[1]

        # Перебираем все признаки
        for feature in range(n_features):
            print(f"\n{'='*60}")
            print(f"🔎 ПРОВЕРЯЕМ ПРИЗНАК {feature}")
            if self.feature_names:
                print(f"   ({self.feature_names[feature]})")
            print(f"{'='*60}")

            # Получаем уникальные значения для данного признака
            unique_values = np.unique(X[:, feature])
            print(f"   Уникальные значения: {unique_values}")

            if len(unique_values) < 2:
                print(f"   ⚠️  Только одно уникальное значение, пропускаем")
                continue

            # Перебираем возможные пороги (между уникальными значениями)
            for i in range(len(unique_values) - 1):
                threshold = (unique_values[i] + unique_values[i + 1]) / 2
                print(f"\n   🎯 Тестируем порог: {threshold:.1f}")
                print(f"      (между {unique_values[i]:.1f} и {unique_values[i + 1]:.1f})")

                # Вычисляем уменьшение дисперсии
                reduction = self.variance_reduction(X, y, feature, threshold)

                # Сохраняем лучшее разбиение
                if reduction > best_reduction:
                    best_reduction = reduction
                    best_feature = feature
                    best_threshold = threshold
                    print(f"\n   🏆 НОВЫЙ ЛИДЕР!")
                    print(f"      Лучший признак: {feature}")
                    if self.feature_names:
                        print(f"      ({self.feature_names[feature]})")
                    print(f"      Лучший порог: {threshold:.1f}")
                    print(f"      Лучшее уменьшение дисперсии: {reduction:.3f}")

        print(f"\n{'🏆'*20}")
        print(f"🏆 ФИНАЛЬНЫЙ РЕЗУЛЬТАТ:")
        print(f"   Лучший признак: {best_feature}")
        if self.feature_names and best_feature is not None:
            print(f"   ({self.feature_names[best_feature]})")
        print(f"   Лучший порог: {best_threshold}")
        print(f"   Лучшее уменьшение дисперсии: {best_reduction:.3f}")
        print(f"{'🏆'*20}")
        return best_feature, best_threshold, best_reduction

    def build_tree(self, X, y, depth=0):
        """Рекурсивно строим дерево"""
        print(f"\n{'🌳'*25}")
        print(f"🌳 УЗЕЛ НА ГЛУБИНЕ {depth}")
        print(f"🌳 Образцов: {len(y)}")
        print(f"🌳 Целевые значения: {sorted(y)}")
        print(f"🌳 Среднее: {np.mean(y):.3f}")
        print(f"🌳 Мин: {np.min(y):.3f}, Макс: {np.max(y):.3f}")
        print(f"{'🌳'*25}")

        # Проверяем условия остановки
        stop_reasons = []

        # 1. Проверка глубины
        if depth >= self.max_depth:
            stop_reasons.append(f"достигнута максимальная глубина ({self.max_depth})")

        # 2. Проверка минимального количества образцов для разбиения
        if len(y) < self.min_samples_split:
            stop_reasons.append(f"слишком мало образцов для разбиения (нужно >= {self.min_samples_split})")

        # 3. Проверка однородности - если дисперсия очень маленькая
        current_variance = np.var(y)
        if current_variance < 0.001:  # Почти нулевая дисперсия
            stop_reasons.append(f"очень низкая дисперсия ({current_variance:.6f}) - значения почти одинаковые")

        # Если есть причины для остановки
        if stop_reasons:
            leaf_value = np.mean(y)
            print(f"🍃 СОЗДАЕМ ЛИСТОВОЙ УЗЕЛ: среднее = {leaf_value:.3f}")
            print(f"   Причины остановки: {', '.join(stop_reasons)}")
            return Node(value=leaf_value)

        # Ищем лучшее разбиение
        best_feature, best_threshold, best_reduction = self.best_split(X, y)

        # 4. Проверка минимального уменьшения дисперсии
        if best_reduction < self.min_variance_reduction or best_feature is None:
            leaf_value = np.mean(y)
            print(f"🍃 СОЗДАЕМ ЛИСТОВОЙ УЗЕЛ: среднее = {leaf_value:.3f}")
            if best_feature is None:
                print(f"   Причина: не найдено подходящее разбиение")
            else:
                print(f"   Причина: уменьшение дисперсии {best_reduction:.3f} < {self.min_variance_reduction}")
            return Node(value=leaf_value)

        print(f"\n🌿 СОЗДАЕМ УЗЕЛ РАЗБИЕНИЯ:")
        print(f"   Признак: {best_feature}")
        if self.feature_names:
            print(f"   ({self.feature_names[best_feature]})")
        print(f"   Порог: {best_threshold:.1f}")
        print(f"   Уменьшение дисперсии: {best_reduction:.3f}")

        # Разбиваем данные
        left_indices = X[:, best_feature] <= best_threshold
        right_indices = ~left_indices

        X_left, y_left = X[left_indices], y[left_indices]
        X_right, y_right = X[right_indices], y[right_indices]

        print(f"   Левая ветка: {len(y_left)} образцов, среднее = {np.mean(y_left):.3f}")
        print(f"   Правая ветка: {len(y_right)} образцов, среднее = {np.mean(y_right):.3f}")

        # Рекурсивно строим левое и правое поддеревья
        print(f"\n⬅️  СТРОИМ ЛЕВОЕ ПОДДЕРЕВО...")
        left_child = self.build_tree(X_left, y_left, depth + 1)

        print(f"\n➡️  СТРОИМ ПРАВОЕ ПОДДЕРЕВО...")
        right_child = self.build_tree(X_right, y_right, depth + 1)

        return Node(best_feature, best_threshold, left_child, right_child)

    def fit(self, X, y, feature_names=None):
        """Обучаем дерево"""
        print("🚀 НАЧИНАЕМ ОБУЧЕНИЕ ДЕРЕВА РЕГРЕССИИ")
        print("="*60)
        print(f"📊 Размер данных: {X.shape}")
        print(f"🎯 Диапазон целевых значений: {np.min(y):.3f} - {np.max(y):.3f}")
        print(f"🎯 Среднее целевое значение: {np.mean(y):.3f}")

        self.feature_names = feature_names
        if feature_names:
            print(f"📝 Названия признаков: {feature_names}")

        print("="*60)

        self.root = self.build_tree(X, y)

        print("\n🎉 ОБУЧЕНИЕ ЗАВЕРШЕНО!")
        print("="*60)

    def predict_sample(self, x):
        """Предсказываем для одного образца"""
        node = self.root

        while node.value is None:  # Пока не дошли до листа
            if x[node.feature] <= node.threshold:
                node = node.left
            else:
                node = node.right

        return node.value

    def predict(self, X):
        """Предсказываем для множества образцов"""
        return np.array([self.predict_sample(x) for x in X])

    def print_tree(self, node=None, depth=0):
        """Выводим структуру дерева"""
        if node is None:
            node = self.root

        indent = "  " * depth
        if node.value is not None:
            print(f"{indent}🍃 Предсказание: {node.value:.3f}")
        else:
            feature_name = f"признак_{node.feature}"
            if self.feature_names:
                feature_name = self.feature_names[node.feature]

            print(f"{indent}🌿 {feature_name} <= {node.threshold:.1f}?")
            print(f"{indent}├─ ДА:")
            self.print_tree(node.left, depth + 1)
            print(f"{indent}└─ НЕТ:")
            self.print_tree(node.right, depth + 1)

# ТЕСТИРОВАНИЕ НА ДАННЫХ О ЦЕНАХ КВАРТИР
if __name__ == "__main__":
    print("🏠 СОЗДАЕМ ТЕСТОВЫЕ ДАННЫЕ О ЦЕНАХ КВАРТИР")
    print("="*80)

    # Создаем данные о квартирах
    # Признак 0: площадь (кв.м), Признак 1: этаж
    # Целевая переменная: цена в тысячах рублей
    X = np.array([
        [50, 2],    # 50 кв.м, 2 этаж
        [60, 3],    # 60 кв.м, 3 этаж
        [45, 1],    # 45 кв.м, 1 этаж
        [80, 5],    # 80 кв.м, 5 этаж
        [90, 7],    # 90 кв.м, 7 этаж
        [55, 2],    # 55 кв.м, 2 этаж
        [75, 4],    # 75 кв.м, 4 этаж
        [65, 3],    # 65 кв.м, 3 этаж
    ])

    # Цены (в тысячах долларов) - зависят от площади и этажа
    y = np.array([
        350,   # 50 кв.м, 2 этаж
        420,   # 60 кв.м, 3 этаж
        320,   # 45 кв.м, 1 этаж (дешевле - 1 этаж)
        580,   # 80 кв.м, 5 этаж
        650,   # 90 кв.м, 7 этаж
        380,   # 55 кв.м, 2 этаж
        520,   # 75 кв.м, 4 этаж
        450,   # 65 кв.м, 3 этаж
    ])

    feature_names = ['Площадь_кв_м', 'Этаж']

    print("🏠 ДАННЫЕ:")
    print("-" * 60)
    print("| Площадь | Этаж | Цена (тыс.$) |")
    print("-" * 60)
    for i in range(len(X)):
        print(f"|   {X[i][0]:2}    |  {X[i][1]:2}  |     {y[i]:4}      |")
    print("-" * 60)

    # Создаем и обучаем дерево
    tree = RegressionTreeDetailed(max_depth=3, min_samples_split=2, min_variance_reduction=1000)
    tree.fit(X, y, feature_names)

    print("\n🌳 СТРУКТУРА ПОЛУЧИВШЕГОСЯ ДЕРЕВА:")
    print("="*60)
    tree.print_tree()

    print("\n🧪 ТЕСТИРОВАНИЕ ПРЕДСКАЗАНИЙ:")
    print("="*60)

    # Тестируем предсказания
    test_X = np.array([
        [70, 4],    # 70 кв.м, 4 этаж
        [40, 1],    # 40 кв.м, 1 этаж
        [95, 8],    # 95 кв.м, 8 этаж
    ])

    predictions = tree.predict(test_X)

    print("📋 РЕЗУЛЬТАТЫ ТЕСТИРОВАНИЯ:")
    print("-" * 70)
    print("| Площадь | Этаж | Предсказание | Объяснение        |")
    print("-" * 70)
    for i in range(len(test_X)):
        area, floor = test_X[i]
        pred = predictions[i]
        print(f"|   {area:2}    |  {floor:2}  |    {pred:6.0f}    | ${pred/1000:.1f}K |")
    print("-" * 70)

    # Показываем, как дерево принимает решения
    print("\n🧠 КАК ДЕРЕВО ПРИНИМАЕТ РЕШЕНИЯ:")
    print("="*60)

    for i, (area, floor) in enumerate(test_X):
        print(f"\n🔍 Квартира {i+1}: {area} кв.м, {floor} этаж")

        node = tree.root
        path = []

        while node.value is None:
            if area <= node.threshold if node.feature == 0 else floor <= node.threshold:
                decision = "ДА"
                node = node.left
            else:
                decision = "НЕТ"
                node = node.right

            feature_name = tree.feature_names[node.feature] if hasattr(node, 'feature') and node.feature is not None else "?"
            if hasattr(node, 'feature') and node.feature is not None:
                current_value = area if node.feature == 0 else floor
                path.append(f"{feature_name} <= {node.threshold:.1f}? {decision} (значение: {current_value})")

        for step in path:
            print(f"   → {step}")
        print(f"   🎯 Финальное предсказание: ${node.value:.0f}K")