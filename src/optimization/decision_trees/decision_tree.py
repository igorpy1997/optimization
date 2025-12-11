import numpy as np
import pandas as pd
from collections import Counter
import math
import matplotlib.pyplot as plt

class Node:
    """Класс для узла дерева"""
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature      # Признак для разбиения
        self.threshold = threshold  # Порог для разбиения
        self.left = left           # Левый дочерний узел
        self.right = right         # Правый дочерний узел
        self.value = value         # Значение для листового узла

class DecisionTreeVisualized:
    def __init__(self, max_depth=100, min_samples_split=2, min_samples_leaf=1):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.root = None
        self.feature_names = None

    def explain_threshold(self, X, feature, threshold):
        """Объясняем что такое порог и как он работает"""
        print(f"\n{'='*80}")
        print(f"🔍 ЧТО ТАКОЕ ПОРОГ {threshold:.1f} ДЛЯ ПРИЗНАКА {feature}")
        print(f"{'='*80}")

        feature_values = X[:, feature]
        left_indices = feature_values <= threshold
        right_indices = ~left_indices

        print(f"📊 Все значения признака {feature}: {sorted(feature_values)}")
        print(f"🔪 ПОРОГ = {threshold:.1f}")
        print(f"")
        print(f"Правило разбиения: если признак_{feature} <= {threshold:.1f}, то идем ВЛЕВО, иначе ВПРАВО")
        print(f"")

        print(f"🔻 ЛЕВАЯ ГРУППА (признак_{feature} <= {threshold:.1f}):")
        left_values = feature_values[left_indices]
        if len(left_values) > 0:
            print(f"   Значения: {sorted(left_values)}")
            print(f"   Количество: {len(left_values)} образцов")
        else:
            print(f"   ПУСТАЯ ГРУППА!")

        print(f"")
        print(f"🔺 ПРАВАЯ ГРУППА (признак_{feature} > {threshold:.1f}):")
        right_values = feature_values[right_indices]
        if len(right_values) > 0:
            print(f"   Значения: {sorted(right_values)}")
            print(f"   Количество: {len(right_values)} образцов")
        else:
            print(f"   ПУСТАЯ ГРУППА!")

        print(f"{'='*80}")
        return left_indices, right_indices

    def entropy(self, y):
        """Вычисляем энтропию"""
        print(f"\n📐 ВЫЧИСЛЯЕМ ЭНТРОПИЮ:")
        print(f"   Количество образцов: {len(y)}")

        # Считаем количество каждого класса
        class_counts = Counter(y)
        print(f"   Распределение классов: {dict(class_counts)}")

        total = len(y)
        entropy = 0

        print(f"   Формула энтропии: -(p1*log2(p1) + p2*log2(p2) + ...)")

        for class_label, count in class_counts.items():
            if count == 0:
                continue
            probability = count / total
            log_prob = math.log2(probability) if probability > 0 else 0
            contribution = -probability * log_prob
            entropy += contribution
            print(f"   Класс {class_label}: {count}/{total} = {probability:.3f}, вклад = {contribution:.3f}")

        print(f"   📊 ИТОГОВАЯ ЭНТРОПИЯ: {entropy:.3f}")

        if entropy == 0:
            print(f"   🎯 ИДЕАЛЬНО! Все образцы одного класса (чистый узел)")
        elif entropy > 0.9:
            print(f"   😵 ХАОС! Очень высокая неопределенность")
        else:
            print(f"   😐 Средняя неопределенность")

        return entropy

    def information_gain(self, X, y, feature, threshold):
        """Вычисляем информационный выигрыш для конкретного разбиения"""
        print(f"\n🎯 ПРОВЕРЯЕМ РАЗБИЕНИЕ:")
        print(f"   Признак: {feature}")
        print(f"   Порог: {threshold:.1f}")

        # Объясняем порог
        left_indices, right_indices = self.explain_threshold(X, feature, threshold)

        # Энтропия до разбиения
        print(f"\n📊 ЭНТРОПИЯ ДО РАЗБИЕНИЯ:")
        parent_entropy = self.entropy(y)

        left_y = y[left_indices]
        right_y = y[right_indices]

        print(f"\n📊 ЭНТРОПИЯ ЛЕВОЙ ГРУППЫ ({len(left_y)} образцов):")
        if len(left_y) == 0:
            print(f"   ⚠️  ГРУППА ПУСТАЯ!")
            return 0
        left_entropy = self.entropy(left_y)

        print(f"\n📊 ЭНТРОПИЯ ПРАВОЙ ГРУППЫ ({len(right_y)} образцов):")
        if len(right_y) == 0:
            print(f"   ⚠️  ГРУППА ПУСТАЯ!")
            return 0
        right_entropy = self.entropy(right_y)

        # Взвешенная энтропия
        total = len(y)
        left_weight = len(left_y) / total
        right_weight = len(right_y) / total
        weighted_entropy = left_weight * left_entropy + right_weight * right_entropy

        print(f"\n🧮 ВЫЧИСЛЯЕМ ИНФОРМАЦИОННЫЙ ВЫИГРЫШ:")
        print(f"   Вес левой группы: {len(left_y)}/{total} = {left_weight:.3f}")
        print(f"   Вес правой группы: {len(right_y)}/{total} = {right_weight:.3f}")
        print(f"   Взвешенная энтропия = {left_weight:.3f}*{left_entropy:.3f} + {right_weight:.3f}*{right_entropy:.3f} = {weighted_entropy:.3f}")

        # Информационный выигрыш
        info_gain = parent_entropy - weighted_entropy
        print(f"   📈 ИНФОРМАЦИОННЫЙ ВЫИГРЫШ = {parent_entropy:.3f} - {weighted_entropy:.3f} = {info_gain:.3f}")

        if info_gain > 0.8:
            print(f"   🔥 ОТЛИЧНОЕ разбиение!")
        elif info_gain > 0.3:
            print(f"   👍 Хорошее разбиение")
        elif info_gain > 0.1:
            print(f"   😐 Среднее разбиение")
        else:
            print(f"   👎 Плохое разбиение")

        return info_gain

    def best_split(self, X, y):
        """Находим лучшее разбиение"""
        print(f"\n{'🔍'*20}")
        print(f"🔍 ИЩЕМ ЛУЧШЕЕ РАЗБИЕНИЕ ДЛЯ {len(y)} ОБРАЗЦОВ")
        print(f"{'🔍'*20}")

        best_gain = 0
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
                print(f"      (между {unique_values[i]} и {unique_values[i + 1]})")

                # Вычисляем информационный выигрыш
                gain = self.information_gain(X, y, feature, threshold)

                # Сохраняем лучшее разбиение
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature
                    best_threshold = threshold
                    print(f"\n   🏆 НОВЫЙ ЛИДЕР!")
                    print(f"      Лучший признак: {feature}")
                    print(f"      Лучший порог: {threshold:.1f}")
                    print(f"      Лучший выигрыш: {gain:.3f}")

        print(f"\n{'🏆'*20}")
        print(f"🏆 ФИНАЛЬНЫЙ РЕЗУЛЬТАТ:")
        print(f"   Лучший признак: {best_feature}")
        if self.feature_names and best_feature is not None:
            print(f"   ({self.feature_names[best_feature]})")
        print(f"   Лучший порог: {best_threshold}")
        print(f"   Лучший выигрыш: {best_gain:.3f}")
        print(f"{'🏆'*20}")
        return best_feature, best_threshold, best_gain

    def build_tree(self, X, y, depth=0):
        """Рекурсивно строим дерево"""
        print(f"\n{'🌳'*25}")
        print(f"🌳 УЗЕЛ НА ГЛУБИНЕ {depth}")
        print(f"🌳 Образцов: {len(y)}")
        print(f"🌳 Классы: {dict(Counter(y))}")
        print(f"{'🌳'*25}")

        # Проверяем условия остановки
        if (depth >= self.max_depth or
                len(y) < self.min_samples_split or
                len(np.unique(y)) == 1):

            # Создаем листовой узел
            most_common_class = Counter(y).most_common(1)[0][0]
            print(f"\n🍃 СОЗДАЕМ ЛИСТОВОЙ УЗЕЛ")
            print(f"   Предсказание: класс {most_common_class}")
            print(f"   Причина: ", end="")
            if depth >= self.max_depth:
                print("достигнута максимальная глубина")
            elif len(y) < self.min_samples_split:
                print("слишком мало образцов")
            else:
                print("все образцы одного класса")
            return Node(value=most_common_class)

        # Ищем лучшее разбиение
        best_feature, best_threshold, best_gain = self.best_split(X, y)

        # Если нет хорошего разбиения, создаем листовой узел
        if best_gain == 0:
            most_common_class = Counter(y).most_common(1)[0][0]
            print(f"\n🍃 СОЗДАЕМ ЛИСТОВОЙ УЗЕЛ (нет хорошего разбиения)")
            print(f"   Предсказание: класс {most_common_class}")
            return Node(value=most_common_class)

        # Разбиваем данные
        left_indices = X[:, best_feature] <= best_threshold
        right_indices = ~left_indices

        X_left, y_left = X[left_indices], y[left_indices]
        X_right, y_right = X[right_indices], y[right_indices]

        print(f"\n🌿 СОЗДАЕМ УЗЕЛ РАЗБИЕНИЯ:")
        print(f"   Признак: {best_feature}")
        if self.feature_names:
            print(f"   ({self.feature_names[best_feature]})")
        print(f"   Порог: {best_threshold:.1f}")
        print(f"   Левая ветка: {len(y_left)} образцов → {dict(Counter(y_left))}")
        print(f"   Правая ветка: {len(y_right)} образцов → {dict(Counter(y_right))}")

        # Рекурсивно строим левое и правое поддеревья
        print(f"\n⬅️  СТРОИМ ЛЕВОЕ ПОДДЕРЕВО...")
        left_child = self.build_tree(X_left, y_left, depth + 1)

        print(f"\n➡️  СТРОИМ ПРАВОЕ ПОДДЕРЕВО...")
        right_child = self.build_tree(X_right, y_right, depth + 1)

        return Node(best_feature, best_threshold, left_child, right_child)

    def fit(self, X, y, feature_names=None):
        """Обучаем дерево"""
        print("🚀 НАЧИНАЕМ ОБУЧЕНИЕ ДЕРЕВА РЕШЕНИЙ")
        print("="*60)
        print(f"📊 Размер данных: {X.shape}")
        print(f"🎯 Классы: {np.unique(y)}")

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
            print(f"{indent}🍃 Предсказание: класс {node.value}")
        else:
            feature_name = f"признак_{node.feature}"
            if self.feature_names:
                feature_name = self.feature_names[node.feature]

            print(f"{indent}🌿 {feature_name} <= {node.threshold:.1f}?")
            print(f"{indent}├─ ДА:")
            self.print_tree(node.left, depth + 1)
            print(f"{indent}└─ НЕТ:")
            self.print_tree(node.right, depth + 1)

    def visualize_data(self, X, y, feature_names=None):
        """Визуализируем данные"""
        if X.shape[1] != 2:
            print("⚠️  Визуализация доступна только для 2D данных")
            return

        plt.figure(figsize=(10, 6))

        # Раскрашиваем точки по классам
        colors = ['red', 'blue', 'green', 'purple']
        for i, class_label in enumerate(np.unique(y)):
            mask = y == class_label
            plt.scatter(X[mask, 0], X[mask, 1],
                        c=colors[i % len(colors)],
                        label=f'Класс {class_label}',
                        s=100, alpha=0.7)

        # Подписываем оси
        if feature_names:
            plt.xlabel(feature_names[0], fontsize=12)
            plt.ylabel(feature_names[1], fontsize=12)
        else:
            plt.xlabel('Признак 0', fontsize=12)
            plt.ylabel('Признак 1', fontsize=12)

        plt.title('Визуализация данных', fontsize=14)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

# ТЕСТИРОВАНИЕ С ВИЗУАЛИЗАЦИЕЙ
if __name__ == "__main__":
    print("🎯 СОЗДАЕМ ТЕСТОВЫЕ ДАННЫЕ")
    print("="*80)

    # Создаем простые данные для демонстрации
    X = np.array([
        [25, 30000],   # молодой, низкая зарплата -> не покупает
        [35, 80000],   # средний возраст, высокая зарплата -> покупает
        [45, 90000],   # старший, высокая зарплата -> покупает
        [23, 25000],   # молодой, низкая зарплата -> не покупает
        [37, 75000],   # средний возраст, высокая зарплата -> покупает
        [29, 40000],   # молодой, средняя зарплата -> не покупает
        [41, 85000],   # старший, высокая зарплата -> покупает
        [26, 35000],   # молодой, низкая зарплата -> не покупает
    ])

    y = np.array([0, 1, 1, 0, 1, 0, 1, 0])
    feature_names = ['Возраст', 'Зарплата']

    print("📊 ДАННЫЕ:")
    print("-" * 50)
    print("| Возраст | Зарплата | Покупает машину |")
    print("-" * 50)
    for i in range(len(X)):
        print(f"|   {X[i][0]:2}    |  {X[i][1]:6}  |        {y[i]}        |")
    print("-" * 50)

    # Создаем и обучаем дерево
    tree = DecisionTreeVisualized(max_depth=3)
    tree.fit(X, y, feature_names)

    print("\n🌳 СТРУКТУРА ПОЛУЧИВШЕГОСЯ ДЕРЕВА:")
    print("="*60)
    tree.print_tree()

    print("\n🧪 ТЕСТИРОВАНИЕ ПРЕДСКАЗАНИЙ:")
    print("="*60)

    # Тестируем предсказания
    test_X = np.array([
        [30, 50000],   # молодой, средняя зарплата
        [40, 95000],   # старший, очень высокая зарплата
        [22, 20000],   # очень молодой, низкая зарплата
    ])

    predictions = tree.predict(test_X)

    print("📋 РЕЗУЛЬТАТЫ ТЕСТИРОВАНИЯ:")
    print("-" * 60)
    print("| Возраст | Зарплата | Предсказание | Объяснение |")
    print("-" * 60)
    for i in range(len(test_X)):
        age, salary = test_X[i]
        pred = predictions[i]
        explanation = "Покупает" if pred == 1 else "Не покупает"
        print(f"|   {age:2}    |  {salary:6}  |      {pred}       | {explanation} |")
    print("-" * 60)