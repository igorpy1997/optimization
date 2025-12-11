import numpy as np
from typing import List, Tuple

class Neuron:
    """
    Простой нейрон с сигмоидной активацией
    """
    def __init__(self, weights: np.ndarray, bias: float, name: str = ""):
        self.weights = weights.copy()
        self.bias = bias
        self.name = name

    def feedforward(self, inputs: np.ndarray) -> float:
        """
        Прямое распространение через нейрон
        """
        # Вычисляем взвешенную сумму
        weighted_sum = np.dot(self.weights, inputs) + self.bias

        # Применяем сигмоидную функцию активации
        output = 1 / (1 + np.exp(-weighted_sum))

        print(f"    🧠 Нейрон {self.name}:")
        print(f"       📥 Входы: {inputs}")
        print(f"       ⚖️  Веса: {self.weights}")
        print(f"       ➕ Смещение: {self.bias}")
        print(f"       🧮 Взвешенная сумма: {self.weights} · {inputs} + {self.bias} = {weighted_sum:.6f}")
        print(f"       📈 Сигмоида: 1/(1+e^(-{weighted_sum:.6f})) = {output:.6f}")
        print(f"       📤 Выход: {output:.6f}")
        print()

        return output

class OurNeuralNetwork:
    """
    Нейронная сеть с:
    - 2 входами
    - скрытым слоем с 2 нейронами (h1, h2)
    - выходным слоем с 1 нейроном (o1)

    Все нейроны имеют одинаковые веса и пороги:
    - w = [0, 1]
    - b = 0
    """

    def __init__(self):
        weights = np.array([0, 1])
        bias = 0

        # Создаем нейроны с именами для удобства логирования
        self.h1 = Neuron(weights, bias, "H1 (скрытый)")
        self.h2 = Neuron(weights, bias, "H2 (скрытый)")
        self.o1 = Neuron(weights, bias, "O1 (выходной)")

        print("🚀 Инициализация нейронной сети:")
        print(f"   📊 Веса всех нейронов: {weights}")
        print(f"   📊 Смещение всех нейронов: {bias}")
        print("="*60)

    def feedforward(self, x: np.ndarray) -> float:
        """
        Прямое распространение через всю сеть
        """
        print(f"\n🔥 НАЧИНАЕМ ПРЯМОЕ РАСПРОСТРАНЕНИЕ")
        print(f"🎯 Входной вектор: x = {x}")
        print("="*60)

        # Скрытый слой
        print("📍 СКРЫТЫЙ СЛОЙ:")
        print("-"*30)

        out_h1 = self.h1.feedforward(x)
        out_h2 = self.h2.feedforward(x)

        print(f"✅ Выходы скрытого слоя: h1={out_h1:.6f}, h2={out_h2:.6f}")
        print("="*60)

        # Выходной слой
        print("📍 ВЫХОДНОЙ СЛОЙ:")
        print("-"*30)

        # Входы для выходного нейрона - это выходы скрытого слоя
        hidden_outputs = np.array([out_h1, out_h2])
        out_o1 = self.o1.feedforward(hidden_outputs)

        print(f"🎉 ИТОГОВЫЙ РЕЗУЛЬТАТ: {out_o1:.6f}")
        print("="*60)

        return out_o1

    def step_by_step_analysis(self, x: np.ndarray):
        """
        Пошаговый анализ работы сети с остановками
        """
        print("\n🔬 ПОШАГОВЫЙ АНАЛИЗ НЕЙРОННОЙ СЕТИ")
        print("="*60)

        print(f"Входные данные: {x}")
        input("\n⏸️  Нажмите Enter для продолжения к скрытому слою...")

        # Анализ каждого нейрона скрытого слоя
        print("\n📊 АНАЛИЗ СКРЫТОГО СЛОЯ:")
        print("Каждый нейрон получает полный входной вектор")

        input("\n⏸️  Нажмите Enter для обработки нейрона H1...")
        out_h1 = self.h1.feedforward(x)

        input("\n⏸️  Нажмите Enter для обработки нейрона H2...")
        out_h2 = self.h2.feedforward(x)

        input(f"\n⏸️  Скрытый слой готов! H1={out_h1:.6f}, H2={out_h2:.6f}. Enter для выходного слоя...")

        # Анализ выходного слоя
        print("\n📊 АНАЛИЗ ВЫХОДНОГО СЛОЯ:")
        print("Выходной нейрон получает выходы скрытого слоя")

        hidden_outputs = np.array([out_h1, out_h2])
        input(f"\n⏸️  Входы для O1: {hidden_outputs}. Нажмите Enter для финального расчета...")

        out_o1 = self.o1.feedforward(hidden_outputs)

        print(f"\n🎯 ФИНАЛЬНЫЙ РЕЗУЛЬТАТ: {out_o1:.6f}")

        return out_o1

def main():
    """
    Главная функция для демонстрации работы сети
    """
    print("🤖 ДЕМОНСТРАЦИЯ НЕЙРОННОЙ СЕТИ")
    print("="*60)

    # Создаем сеть
    network = OurNeuralNetwork()

    # Тестовые данные
    x = np.array([2, 3])

    print("\n" + "="*60)
    print("1️⃣  БЫСТРЫЙ ПРОГОН:")
    print("="*60)

    result1 = network.feedforward(x)

    print("\n" + "="*60)
    print("2️⃣  ПОШАГОВЫЙ АНАЛИЗ (с остановками):")
    print("="*60)

    result2 = network.step_by_step_analysis(x)

    print(f"\n✅ Проверка: оба результата одинаковы = {abs(result1 - result2) < 1e-10}")
    print(f"📊 Ожидаемый результат: 0.7216325609518421")
    print(f"📊 Полученный результат: {result1:.16f}")

if __name__ == "__main__":
    main()