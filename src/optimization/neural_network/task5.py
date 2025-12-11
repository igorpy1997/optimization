import numpy as np

def sigmoid(x):
    """Сигмоидная функция активации: f(x) = 1 / (1 + e^(-x))"""
    result = 1 / (1 + np.exp(-x))
    print(f"    sigmoid({x:.4f}) = {result:.4f}")
    return result

def deriv_sigmoid(x):
    """Производная сигмоиды: f'(x) = f(x) * (1 - f(x))"""
    fx = sigmoid(x)
    result = fx * (1 - fx)
    print(f"    deriv_sigmoid({x:.4f}) = {result:.4f}")
    return result

def mse_loss(y_true, y_pred):
    """y_true и y_pred - массивы numpy одинаковой длины."""
    return ((y_true - y_pred) ** 2).mean()

class OurNeuralNetwork:
    """
    Нейронная сеть с:
      - 2 входами
      - скрытым слоем с 2 нейронами (h1, h2)
      - выходной слой с 1 нейроном (o1)
    """

    def __init__(self):
        # Веса
        self.w1 = np.random.normal()
        self.w2 = np.random.normal()
        self.w3 = np.random.normal()
        self.w4 = np.random.normal()
        self.w5 = np.random.normal()
        self.w6 = np.random.normal()

        # Пороги
        self.b1 = np.random.normal()
        self.b2 = np.random.normal()
        self.b3 = np.random.normal()

        print("🔧 Инициализация нейронной сети:")
        print(f"  Веса: w1={self.w1:.4f}, w2={self.w2:.4f}, w3={self.w3:.4f}")
        print(f"        w4={self.w4:.4f}, w5={self.w5:.4f}, w6={self.w6:.4f}")
        print(f"  Пороги: b1={self.b1:.4f}, b2={self.b2:.4f}, b3={self.b3:.4f}")
        print()

    def feedforward(self, x, detailed=False):
        """x is a numpy array with 2 elements."""
        if detailed:
            print(f"🔮 ПРЯМОЙ ПРОХОД для входа [{x[0]}, {x[1]}]:")
            print(f"  Скрытый слой:")
            print(f"    h1_input = w1*x[0] + w2*x[1] + b1 = {self.w1:.4f}*{x[0]} + {self.w2:.4f}*{x[1]} + {self.b1:.4f}")

        h1_input = self.w1 * x[0] + self.w2 * x[1] + self.b1
        if detailed:
            print(f"    h1_input = {h1_input:.4f}")

        h1 = sigmoid(h1_input) if not detailed else self._sigmoid_with_log(h1_input, "h1")

        if detailed:
            print(f"    h2_input = w3*x[0] + w4*x[1] + b2 = {self.w3:.4f}*{x[0]} + {self.w4:.4f}*{x[1]} + {self.b2:.4f}")

        h2_input = self.w3 * x[0] + self.w4 * x[1] + self.b2
        if detailed:
            print(f"    h2_input = {h2_input:.4f}")

        h2 = sigmoid(h2_input) if not detailed else self._sigmoid_with_log(h2_input, "h2")

        if detailed:
            print(f"  Выходной слой:")
            print(f"    o1_input = w5*h1 + w6*h2 + b3 = {self.w5:.4f}*{h1:.4f} + {self.w6:.4f}*{h2:.4f} + {self.b3:.4f}")

        o1_input = self.w5 * h1 + self.w6 * h2 + self.b3
        if detailed:
            print(f"    o1_input = {o1_input:.4f}")

        o1 = sigmoid(o1_input) if not detailed else self._sigmoid_with_log(o1_input, "o1")

        if detailed:
            print(f"  📊 РЕЗУЛЬТАТ: {o1:.4f}")
            print()

        return o1

    def _sigmoid_with_log(self, x, neuron_name):
        """Сигмоида с логированием для конкретного нейрона"""
        result = 1 / (1 + np.exp(-x))
        print(f"    {neuron_name} = sigmoid({x:.4f}) = {result:.4f}")
        return result

    def train(self, data, all_y_trues):
        """
        - data - массив numpy (n x 2) numpy, n = к-во наблюдений в наборе.
        - all_y_trues - массив numpy с n элементами.
          Элементы all_y_trues соответствуют наблюдениям в data.
        """
        learn_rate = 0.1
        epochs = 1000  # сколько раз пройти по всему набору данных

        print(f"🚀 НАЧАЛО ОБУЧЕНИЯ:")
        print(f"  Скорость обучения: {learn_rate}")
        print(f"  Количество эпох: {epochs}")
        print(f"  Размер данных: {len(data)} образцов")
        print("="*80)

        for epoch in range(epochs):
            epoch_loss_sum = 0

            if epoch < 3 or epoch % 100 == 0:  # Детальное логирование только для первых 3 эпох и каждой 100-й
                print(f"\n🔄 ЭПОХА {epoch}:")
                detailed = True
            else:
                detailed = False

            for sample_idx, (x, y_true) in enumerate(zip(data, all_y_trues)):
                if detailed:
                    print(f"\n  📋 ОБРАЗЕЦ {sample_idx + 1}: вход={x}, ожидаемый_выход={y_true}")

                # --- Прямой проход (эти значения нам понадобятся позже)
                sum_h1 = self.w1 * x[0] + self.w2 * x[1] + self.b1
                h1 = sigmoid(sum_h1) if not detailed else self._sigmoid_with_log(sum_h1, "h1")

                sum_h2 = self.w3 * x[0] + self.w4 * x[1] + self.b2
                h2 = sigmoid(sum_h2) if not detailed else self._sigmoid_with_log(sum_h2, "h2")

                sum_o1 = self.w5 * h1 + self.w6 * h2 + self.b3
                o1 = sigmoid(sum_o1) if not detailed else self._sigmoid_with_log(sum_o1, "o1")
                y_pred = o1

                sample_loss = (y_true - y_pred) ** 2
                epoch_loss_sum += sample_loss

                if detailed:
                    print(f"    Предсказание: {y_pred:.4f}")
                    print(f"    Ошибка образца: {sample_loss:.4f}")

                # --- Считаем частные производные.
                if detailed:
                    print(f"\n  🧮 ОБРАТНОЕ РАСПРОСТРАНЕНИЕ:")

                d_L_d_ypred = -2 * (y_true - y_pred)
                if detailed:
                    print(f"    d_L_d_ypred = -2 * ({y_true} - {y_pred:.4f}) = {d_L_d_ypred:.4f}")

                # Нейрон o1
                d_ypred_d_w5 = h1 * (o1 * (1 - o1))
                d_ypred_d_w6 = h2 * (o1 * (1 - o1))
                d_ypred_d_b3 = o1 * (1 - o1)

                if detailed:
                    print(f"    d_ypred_d_w5 = {h1:.4f} * {o1:.4f} * (1 - {o1:.4f}) = {d_ypred_d_w5:.4f}")
                    print(f"    d_ypred_d_w6 = {h2:.4f} * {o1:.4f} * (1 - {o1:.4f}) = {d_ypred_d_w6:.4f}")
                    print(f"    d_ypred_d_b3 = {o1:.4f} * (1 - {o1:.4f}) = {d_ypred_d_b3:.4f}")

                d_ypred_d_h1 = self.w5 * (o1 * (1 - o1))
                d_ypred_d_h2 = self.w6 * (o1 * (1 - o1))

                if detailed:
                    print(f"    d_ypred_d_h1 = {self.w5:.4f} * {o1:.4f} * (1 - {o1:.4f}) = {d_ypred_d_h1:.4f}")
                    print(f"    d_ypred_d_h2 = {self.w6:.4f} * {o1:.4f} * (1 - {o1:.4f}) = {d_ypred_d_h2:.4f}")

                # Нейрон h1
                d_h1_d_w1 = x[0] * (h1 * (1 - h1))
                d_h1_d_w2 = x[1] * (h1 * (1 - h1))
                d_h1_d_b1 = h1 * (1 - h1)

                if detailed:
                    print(f"    d_h1_d_w1 = {x[0]} * {h1:.4f} * (1 - {h1:.4f}) = {d_h1_d_w1:.4f}")
                    print(f"    d_h1_d_w2 = {x[1]} * {h1:.4f} * (1 - {h1:.4f}) = {d_h1_d_w2:.4f}")
                    print(f"    d_h1_d_b1 = {h1:.4f} * (1 - {h1:.4f}) = {d_h1_d_b1:.4f}")

                # Нейрон h2
                d_h2_d_w3 = x[0] * (h2 * (1 - h2))
                d_h2_d_w4 = x[1] * (h2 * (1 - h2))
                d_h2_d_b2 = h2 * (1 - h2)

                if detailed:
                    print(f"    d_h2_d_w3 = {x[0]} * {h2:.4f} * (1 - {h2:.4f}) = {d_h2_d_w3:.4f}")
                    print(f"    d_h2_d_w4 = {x[1]} * {h2:.4f} * (1 - {h2:.4f}) = {d_h2_d_w4:.4f}")
                    print(f"    d_h2_d_b2 = {h2:.4f} * (1 - {h2:.4f}) = {d_h2_d_b2:.4f}")

                # --- Обновляем веса и пороги
                if detailed:
                    print(f"\n  ⚖️ ОБНОВЛЕНИЕ ВЕСОВ (learning_rate = {learn_rate}):")
                    print(f"    Старые веса:")
                    print(f"      w1={self.w1:.4f}, w2={self.w2:.4f}, w3={self.w3:.4f}")
                    print(f"      w4={self.w4:.4f}, w5={self.w5:.4f}, w6={self.w6:.4f}")
                    print(f"      b1={self.b1:.4f}, b2={self.b2:.4f}, b3={self.b3:.4f}")

                # Обновление весов нейрона h1
                delta_w1 = learn_rate * d_L_d_ypred * d_ypred_d_h1 * d_h1_d_w1
                delta_w2 = learn_rate * d_L_d_ypred * d_ypred_d_h1 * d_h1_d_w2
                delta_b1 = learn_rate * d_L_d_ypred * d_ypred_d_h1 * d_h1_d_b1

                self.w1 -= delta_w1
                self.w2 -= delta_w2
                self.b1 -= delta_b1

                # Обновление весов нейрона h2
                delta_w3 = learn_rate * d_L_d_ypred * d_ypred_d_h2 * d_h2_d_w3
                delta_w4 = learn_rate * d_L_d_ypred * d_ypred_d_h2 * d_h2_d_w4
                delta_b2 = learn_rate * d_L_d_ypred * d_ypred_d_h2 * d_h2_d_b2

                self.w3 -= delta_w3
                self.w4 -= delta_w4
                self.b2 -= delta_b2

                # Обновление весов нейрона o1
                delta_w5 = learn_rate * d_L_d_ypred * d_ypred_d_w5
                delta_w6 = learn_rate * d_L_d_ypred * d_ypred_d_w6
                delta_b3 = learn_rate * d_L_d_ypred * d_ypred_d_b3

                self.w5 -= delta_w5
                self.w6 -= delta_w6
                self.b3 -= delta_b3

                if detailed:
                    print(f"    Дельты:")
                    print(f"      Δw1={delta_w1:.6f}, Δw2={delta_w2:.6f}, Δw3={delta_w3:.6f}")
                    print(f"      Δw4={delta_w4:.6f}, Δw5={delta_w5:.6f}, Δw6={delta_w6:.6f}")
                    print(f"      Δb1={delta_b1:.6f}, Δb2={delta_b2:.6f}, Δb3={delta_b3:.6f}")
                    print(f"    Новые веса:")
                    print(f"      w1={self.w1:.4f}, w2={self.w2:.4f}, w3={self.w3:.4f}")
                    print(f"      w4={self.w4:.4f}, w5={self.w5:.4f}, w6={self.w6:.4f}")
                    print(f"      b1={self.b1:.4f}, b2={self.b2:.4f}, b3={self.b3:.4f}")

            # --- Считаем полные потери в конце каждой эпохи
            if epoch % 10 == 0:
                y_preds = np.apply_along_axis(self.feedforward, 1, data)
                loss = mse_loss(all_y_trues, y_preds)
                print(f"\n📈 Эпоха {epoch:4d} - Потери: {loss:.6f}")

                if epoch % 50 == 0 and epoch > 0:
                    print(f"    Текущие предсказания:")
                    for i, (sample, pred) in enumerate(zip(data, y_preds)):
                        print(f"      Образец {i+1} {sample} -> {pred:.4f} (ожидалось {all_y_trues[i]})")

        print("\n" + "="*80)
        print("🎯 ОБУЧЕНИЕ ЗАВЕРШЕНО!")

        # Финальные предсказания
        print("\n🔮 ФИНАЛЬНЫЕ РЕЗУЛЬТАТЫ:")
        final_predictions = []
        for i, x in enumerate(data):
            pred = self.feedforward(x, detailed=True)
            final_predictions.append(pred)
            print(f"  Образец {i+1}: {x} -> {pred:.4f} (ожидалось {all_y_trues[i]}, ошибка: {abs(pred - all_y_trues[i]):.4f})")

        final_loss = mse_loss(all_y_trues, np.array(final_predictions))
        print(f"\n📊 Финальная потеря: {final_loss:.6f}")

# Определим набор данных
data = np.array([
    [-2, -1],  # Алиса
    [25, 6],   # Боб
    [17, 4],   # Чарли
    [-15, -6], # Диана
])
all_y_trues = np.array([
    1, # Алиса
    0, # Боб
    0, # Чарли
    1, # Диана
])

print("📊 НАБОР ДАННЫХ:")
print("  Входы -> Ожидаемые выходы")
for i, (x, y) in enumerate(zip(data, all_y_trues)):
    name = ["Алиса", "Боб", "Чарли", "Диана"][i]
    print(f"  {name:8}: {x} -> {y}")
print()

# Обучаем нашу нейронную сеть!
network = OurNeuralNetwork()
network.train(data, all_y_trues)