import numpy as np
from collections import Counter
import math

class DecisionTreeWithPrevention:
    def __init__(self,
                 max_depth=100,
                 min_samples_split=2,
                 min_samples_leaf=1,
                 min_info_gain=0.0):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_info_gain = min_info_gain
        self.root = None

    def entropy(self, y):
        if len(y) == 0:
            return 0
        class_counts = Counter(y)
        total = len(y)
        entropy = 0
        for count in class_counts.values():
            if count == 0:
                continue
            probability = count / total
            entropy -= probability * math.log2(probability)
        return entropy

    def information_gain(self, X, y, feature, threshold):
        parent_entropy = self.entropy(y)

        left_indices = X[:, feature] <= threshold
        right_indices = ~left_indices

        left_y = y[left_indices]
        right_y = y[right_indices]

        if len(left_y) == 0 or len(right_y) == 0:
            return 0

        # Проверяем условие min_samples_leaf
        if len(left_y) < self.min_samples_leaf or len(right_y) < self.min_samples_leaf:
            return 0

        left_entropy = self.entropy(left_y)
        right_entropy = self.entropy(right_y)

        total = len(y)
        weighted_entropy = (len(left_y) / total) * left_entropy + (len(right_y) / total) * right_entropy

        return parent_entropy - weighted_entropy

    def best_split(self, X, y):
        best_gain = 0
        best_feature = None
        best_threshold = None

        n_features = X.shape[1]

        for feature in range(n_features):
            unique_values = np.unique(X[:, feature])

            if len(unique_values) < 2:
                continue

            for i in range(len(unique_values) - 1):
                threshold = (unique_values[i] + unique_values[i + 1]) / 2
                gain = self.information_gain(X, y, feature, threshold)

                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature
                    best_threshold = threshold

        return best_feature, best_threshold, best_gain

    def build_tree(self, X, y, depth=0):
        print(f"\n{'  ' * depth}📍 УЗЕЛ НА ГЛУБИНЕ {depth}")
        print(f"{'  ' * depth}   Образцов: {len(y)}")
        print(f"{'  ' * depth}   Классы: {dict(Counter(y))}")

        # 🛑 ПРОВЕРКА УСЛОВИЙ ОСТАНОВКИ
        stop_reasons = []

        # 1. Проверка глубины
        if depth >= self.max_depth:
            stop_reasons.append(f"достигнута максимальная глубина ({self.max_depth})")

        # 2. Проверка минимального количества образцов для разбиения
        if len(y) < self.min_samples_split:
            stop_reasons.append(f"слишком мало образцов для разбиения (нужно >= {self.min_samples_split})")

        # 3. Проверка чистоты узла
        if len(np.unique(y)) == 1:
            stop_reasons.append("все образцы одного класса (чистый узел)")

        # Если есть причины для остановки
        if stop_reasons:
            most_common_class = Counter(y).most_common(1)[0][0]
            print(f"{'  ' * depth}🍃 СОЗДАЕМ ЛИСТОВОЙ УЗЕЛ: класс {most_common_class}")
            print(f"{'  ' * depth}   Причины остановки: {', '.join(stop_reasons)}")
            return {'value': most_common_class, 'samples': len(y)}

        # Ищем лучшее разбиение
        best_feature, best_threshold, best_gain = self.best_split(X, y)

        # 4. Проверка минимального информационного выигрыша
        if best_gain < self.min_info_gain or best_feature is None:
            most_common_class = Counter(y).most_common(1)[0][0]
            print(f"{'  ' * depth}🍃 СОЗДАЕМ ЛИСТОВОЙ УЗЕЛ: класс {most_common_class}")
            if best_feature is None:
                print(f"{'  ' * depth}   Причина: не найдено подходящее разбиение")
            else:
                print(f"{'  ' * depth}   Причина: информационный выигрыш {best_gain:.3f} < {self.min_info_gain}")
            return {'value': most_common_class, 'samples': len(y)}

        print(f"{'  ' * depth}🌿 СОЗДАЕМ УЗЕЛ РАЗБИЕНИЯ:")
        threshold_str = f"{best_threshold:.1f}" if best_threshold is not None else "None"
        print(f"{'  ' * depth}   Признак: {best_feature}, Порог: {threshold_str}")
        print(f"{'  ' * depth}   Информационный выигрыш: {best_gain:.3f}")

        # Разбиваем данные
        left_indices = X[:, best_feature] <= best_threshold
        right_indices = ~left_indices

        X_left, y_left = X[left_indices], y[left_indices]
        X_right, y_right = X[right_indices], y[right_indices]

        print(f"{'  ' * depth}   Левая ветка: {len(y_left)} образцов")
        print(f"{'  ' * depth}   Правая ветка: {len(y_right)} образцов")

        # Рекурсивно строим поддеревья
        left_child = self.build_tree(X_left, y_left, depth + 1)
        right_child = self.build_tree(X_right, y_right, depth + 1)

        return {
            'feature': best_feature,
            'threshold': best_threshold,
            'left': left_child,
            'right': right_child,
            'gain': best_gain,
            'samples': len(y)
        }

    def fit(self, X, y):
        print("🚀 ОБУЧЕНИЕ С ЗАЩИТОЙ ОТ ПЕРЕОБУЧЕНИЯ")
        print("="*60)
        print(f"Параметры защиты:")
        print(f"  max_depth: {self.max_depth}")
        print(f"  min_samples_split: {self.min_samples_split}")
        print(f"  min_samples_leaf: {self.min_samples_leaf}")
        print(f"  min_info_gain: {self.min_info_gain}")
        print("="*60)

        self.root = self.build_tree(X, y)

        print("\n🎉 ОБУЧЕНИЕ ЗАВЕРШЕНО!")

    def count_nodes(self, node=None):
        """Считаем количество узлов в дереве"""
        if node is None:
            node = self.root

        if 'value' in node:  # Листовой узел
            return 1

        return 1 + self.count_nodes(node['left']) + self.count_nodes(node['right'])

    def get_depth(self, node=None):
        """Получаем глубину дерева"""
        if node is None:
            node = self.root

        if 'value' in node:  # Листовой узел
            return 1

        return 1 + max(self.get_depth(node['left']), self.get_depth(node['right']))

# ДЕМОНСТРАЦИЯ РАЗНЫХ СТРАТЕГИЙ
def demonstrate_overfitting_prevention():
    print("🎯 ДЕМОНСТРАЦИЯ ЗАЩИТЫ ОТ ПЕРЕОБУЧЕНИЯ")
    print("="*80)

    # Создаем данные, которые могут привести к переобучению
    np.random.seed(42)
    X = np.random.rand(20, 2) * 100
    y = np.random.choice([0, 1], 20)  # Случайные метки - идеально для переобучения!

    print("📊 ДАННЫЕ (случайные, склонные к переобучению):")
    print(f"Размер: {X.shape}")
    print(f"Классы: {dict(Counter(y))}")

    strategies = [
        ("БЕЗ ОГРАНИЧЕНИЙ", {}),
        ("ОГРАНИЧЕНИЕ ГЛУБИНЫ", {"max_depth": 3}),
        ("МИНИМУМ ОБРАЗЦОВ", {"min_samples_split": 5}),
        ("МИНИМУМ В ЛИСТЬЯХ", {"min_samples_leaf": 3}),
        ("МИНИМАЛЬНЫЙ ВЫИГРЫШ", {"min_info_gain": 0.1}),
        ("ВСЕ ВМЕСТЕ", {
            "max_depth": 3,
            "min_samples_split": 4,
            "min_samples_leaf": 2,
            "min_info_gain": 0.05
        })
    ]

    for name, params in strategies:
        print(f"\n{'🔬' * 20}")
        print(f"🔬 СТРАТЕГИЯ: {name}")
        print(f"{'🔬' * 20}")

        tree = DecisionTreeWithPrevention(**params)
        tree.fit(X, y)

        nodes = tree.count_nodes()
        depth = tree.get_depth()

        print(f"\n📊 РЕЗУЛЬТАТ:")
        print(f"  Количество узлов: {nodes}")
        print(f"  Глубина дерева: {depth}")

        if nodes > 15:
            print(f"  ⚠️  ВОЗМОЖНОЕ ПЕРЕОБУЧЕНИЕ! Слишком много узлов")
        elif nodes < 3:
            print(f"  😴 ВОЗМОЖНОЕ НЕДООБУЧЕНИЕ! Слишком простое дерево")
        else:
            print(f"  ✅ ОПТИМАЛЬНАЯ СЛОЖНОСТЬ")

if __name__ == "__main__":
    demonstrate_overfitting_prevention()