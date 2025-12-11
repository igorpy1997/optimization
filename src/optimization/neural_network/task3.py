import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
import os

def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

def deriv_sigmoid(x):
    fx = sigmoid(x)
    return fx * (1 - fx)

def mse_loss(y_true, y_pred):
    return ((y_true - y_pred) ** 2).mean()

class SimpleNeuralNetwork:
    def __init__(self):
        np.random.seed(42)
        self.w1 = np.random.normal()
        self.w2 = np.random.normal()
        self.w3 = np.random.normal()
        self.w4 = np.random.normal()
        self.w5 = np.random.normal()
        self.w6 = np.random.normal()

        self.b1 = np.random.normal()
        self.b2 = np.random.normal()
        self.b3 = np.random.normal()

        self.loss_history = []

    def feedforward(self, x):
        h1 = sigmoid(self.w1 * x[0] + self.w2 * x[1] + self.b1)
        h2 = sigmoid(self.w3 * x[0] + self.w4 * x[1] + self.b2)
        o1 = sigmoid(self.w5 * h1 + self.w6 * h2 + self.b3)
        return o1

    def feedforward_detailed(self, x):
        """Возвращает детальные промежуточные вычисления"""
        sum_h1 = self.w1 * x[0] + self.w2 * x[1] + self.b1
        h1 = sigmoid(sum_h1)

        sum_h2 = self.w3 * x[0] + self.w4 * x[1] + self.b2
        h2 = sigmoid(sum_h2)

        sum_o1 = self.w5 * h1 + self.w6 * h2 + self.b3
        o1 = sigmoid(sum_o1)

        return {
            'x1': x[0], 'x2': x[1],
            'sum_h1': sum_h1, 'h1': h1,
            'sum_h2': sum_h2, 'h2': h2,
            'sum_o1': sum_o1, 'o1': o1
        }

    def train(self, data, all_y_trues, epochs=1000, learn_rate=0.1, save_interval=100, output_dir='network_plots'):
        os.makedirs(output_dir, exist_ok=True)

        # Сохраняем начальное состояние
        self.save_network_diagram(0, data, all_y_trues, output_dir)

        for epoch in range(epochs):
            for x, y_true in zip(data, all_y_trues):
                # Forward pass
                sum_h1 = self.w1 * x[0] + self.w2 * x[1] + self.b1
                h1 = sigmoid(sum_h1)

                sum_h2 = self.w3 * x[0] + self.w4 * x[1] + self.b2
                h2 = sigmoid(sum_h2)

                sum_o1 = self.w5 * h1 + self.w6 * h2 + self.b3
                o1 = sigmoid(sum_o1)
                y_pred = o1

                # Backward pass
                d_L_d_ypred = -2 * (y_true - y_pred)

                # Output layer gradients
                d_ypred_d_w5 = h1 * deriv_sigmoid(sum_o1)
                d_ypred_d_w6 = h2 * deriv_sigmoid(sum_o1)
                d_ypred_d_b3 = deriv_sigmoid(sum_o1)

                d_ypred_d_h1 = self.w5 * deriv_sigmoid(sum_o1)
                d_ypred_d_h2 = self.w6 * deriv_sigmoid(sum_o1)

                # Hidden layer gradients
                d_h1_d_w1 = x[0] * deriv_sigmoid(sum_h1)
                d_h1_d_w2 = x[1] * deriv_sigmoid(sum_h1)
                d_h1_d_b1 = deriv_sigmoid(sum_h1)

                d_h2_d_w3 = x[0] * deriv_sigmoid(sum_h2)
                d_h2_d_w4 = x[1] * deriv_sigmoid(sum_h2)
                d_h2_d_b2 = deriv_sigmoid(sum_h2)

                # Update weights
                self.w1 -= learn_rate * d_L_d_ypred * d_ypred_d_h1 * d_h1_d_w1
                self.w2 -= learn_rate * d_L_d_ypred * d_ypred_d_h1 * d_h1_d_w2
                self.b1 -= learn_rate * d_L_d_ypred * d_ypred_d_h1 * d_h1_d_b1

                self.w3 -= learn_rate * d_L_d_ypred * d_ypred_d_h2 * d_h2_d_w3
                self.w4 -= learn_rate * d_L_d_ypred * d_ypred_d_h2 * d_h2_d_w4
                self.b2 -= learn_rate * d_L_d_ypred * d_ypred_d_h2 * d_h2_d_b2

                self.w5 -= learn_rate * d_L_d_ypred * d_ypred_d_w5
                self.w6 -= learn_rate * d_L_d_ypred * d_ypred_d_w6
                self.b3 -= learn_rate * d_L_d_ypred * d_ypred_d_b3

            # Calculate loss
            y_preds = np.apply_along_axis(self.feedforward, 1, data)
            loss = mse_loss(all_y_trues, y_preds)
            self.loss_history.append(loss)

            # Save network diagram every save_interval epochs
            if (epoch + 1) % save_interval == 0:
                self.save_network_diagram(epoch + 1, data, all_y_trues, output_dir)
                print(f"Epoch {epoch + 1}, Loss: {loss:.6f} - сохранена диаграмма")

    def save_network_diagram(self, epoch, data, all_y_trues, output_dir):
        """Сохраняет диаграмму архитектуры с формулами и расчетами"""

        fig, ax = plt.subplots(figsize=(20, 14))
        ax.set_xlim(-1, 21)
        ax.set_ylim(-2, 12)
        ax.axis('off')

        # Заголовок
        ax.text(10, 11, f'Neural Network - Epoch {epoch}',
                fontsize=20, fontweight='bold', ha='center')

        # Позиции нейронов
        input_pos = [(2, 8), (2, 5)]
        hidden_pos = [(8, 8.5), (8, 4.5)]
        output_pos = [(14, 6.5)]

        # Рисуем нейроны
        # Входной слой
        for i, pos in enumerate(input_pos):
            circle = Circle(pos, 0.4, color='lightblue', ec='black', linewidth=2)
            ax.add_patch(circle)
            ax.text(pos[0], pos[1], f'x{i+1}', ha='center', va='center',
                    fontsize=14, fontweight='bold')
            ax.text(pos[0], pos[1]-1, f'Input Layer', ha='center', va='center',
                    fontsize=10, style='italic')

        # Скрытый слой
        for i, pos in enumerate(hidden_pos):
            circle = Circle(pos, 0.4, color='lightgreen', ec='black', linewidth=2)
            ax.add_patch(circle)
            ax.text(pos[0], pos[1], f'h{i+1}', ha='center', va='center',
                    fontsize=14, fontweight='bold')
            if i == 0:
                ax.text(pos[0], pos[1]+1.2, f'Hidden Layer', ha='center', va='center',
                        fontsize=10, style='italic')

        # Выходной слой
        for i, pos in enumerate(output_pos):
            circle = Circle(pos, 0.4, color='lightcoral', ec='black', linewidth=2)
            ax.add_patch(circle)
            ax.text(pos[0], pos[1], 'o1', ha='center', va='center',
                    fontsize=14, fontweight='bold')
            ax.text(pos[0], pos[1]+1, f'Output Layer', ha='center', va='center',
                    fontsize=10, style='italic')

        # Рисуем связи с весами
        connections = [
            (input_pos[0], hidden_pos[0], self.w1, 'w1'),
            (input_pos[1], hidden_pos[0], self.w2, 'w2'),
            (input_pos[0], hidden_pos[1], self.w3, 'w3'),
            (input_pos[1], hidden_pos[1], self.w4, 'w4'),
            (hidden_pos[0], output_pos[0], self.w5, 'w5'),
            (hidden_pos[1], output_pos[0], self.w6, 'w6'),
        ]

        max_weight = max(abs(w) for _, _, w, _ in connections)

        for start, end, weight, name in connections:
            # Толщина и цвет линии
            thickness = 2 + 4 * abs(weight) / max_weight if max_weight > 0 else 2
            color = 'red' if weight < 0 else 'blue'
            alpha = 0.5 + 0.5 * abs(weight) / max_weight if max_weight > 0 else 0.5

            ax.plot([start[0], end[0]], [start[1], end[1]],
                    color=color, linewidth=thickness, alpha=alpha)

            # Подпись веса
            mid_x, mid_y = (start[0] + end[0])/2, (start[1] + end[1])/2
            offset_y = 0.3 if start[1] > end[1] else -0.3
            ax.text(mid_x, mid_y + offset_y, f'{name}={weight:.3f}',
                    ha='center', va='center', fontsize=10, fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.2", facecolor='white', alpha=0.9))

        # Bias'ы
        bias_info = [
            (hidden_pos[0], self.b1, 'b1'),
            (hidden_pos[1], self.b2, 'b2'),
            (output_pos[0], self.b3, 'b3')
        ]

        for pos, bias, name in bias_info:
            ax.text(pos[0], pos[1]-0.8, f'{name}={bias:.3f}', ha='center', va='center',
                    fontsize=10, fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.2", facecolor='yellow', alpha=0.8))

        # Формулы и расчеты для первого примера данных
        first_sample = data[0]  # Alice
        calc = self.feedforward_detailed(first_sample)

        # Добавляем формулы
        formula_x = 16
        ax.text(formula_x, 10.5, 'Расчеты для Alice [-2, -1]:',
                fontsize=14, fontweight='bold')

        # Входы
        ax.text(formula_x, 9.8, f"x₁ = {calc['x1']:.1f}, x₂ = {calc['x2']:.1f}",
                fontsize=12, bbox=dict(boxstyle="round,pad=0.3", facecolor='lightblue', alpha=0.7))

        # Скрытый слой
        ax.text(formula_x, 9.2, 'Скрытый слой:', fontsize=12, fontweight='bold')
        ax.text(formula_x, 8.8, f"sum_h₁ = w₁×x₁ + w₂×x₂ + b₁", fontsize=10)
        ax.text(formula_x, 8.5, f"sum_h₁ = {self.w1:.3f}×{calc['x1']:.1f} + {self.w2:.3f}×{calc['x2']:.1f} + {self.b1:.3f} = {calc['sum_h1']:.3f}",
                fontsize=10, color='blue')
        ax.text(formula_x, 8.2, f"h₁ = σ({calc['sum_h1']:.3f}) = {calc['h1']:.3f}",
                fontsize=10, fontweight='bold', color='green')

        ax.text(formula_x, 7.7, f"sum_h₂ = {self.w3:.3f}×{calc['x1']:.1f} + {self.w4:.3f}×{calc['x2']:.1f} + {self.b2:.3f} = {calc['sum_h2']:.3f}",
                fontsize=10, color='blue')
        ax.text(formula_x, 7.4, f"h₂ = σ({calc['sum_h2']:.3f}) = {calc['h2']:.3f}",
                fontsize=10, fontweight='bold', color='green')

        # Выходной слой
        ax.text(formula_x, 6.8, 'Выходной слой:', fontsize=12, fontweight='bold')
        ax.text(formula_x, 6.4, f"sum_o₁ = w₅×h₁ + w₆×h₂ + b₃", fontsize=10)
        ax.text(formula_x, 6.1, f"sum_o₁ = {self.w5:.3f}×{calc['h1']:.3f} + {self.w6:.3f}×{calc['h2']:.3f} + {self.b3:.3f} = {calc['sum_o1']:.3f}",
                fontsize=10, color='blue')
        ax.text(formula_x, 5.8, f"o₁ = σ({calc['sum_o1']:.3f}) = {calc['o1']:.3f}",
                fontsize=10, fontweight='bold', color='red',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='lightcoral', alpha=0.7))

        # Функция активации
        ax.text(formula_x, 5.2, 'Функция активации:', fontsize=12, fontweight='bold')
        ax.text(formula_x, 4.8, 'σ(x) = 1 / (1 + e⁻ˣ)', fontsize=12,
                bbox=dict(boxstyle="round,pad=0.3", facecolor='lightyellow', alpha=0.8))

        # Статистика обучения
        if self.loss_history:
            current_loss = self.loss_history[-1]
            ax.text(formula_x, 4.2, f'Текущий Loss: {current_loss:.6f}',
                    fontsize=12, fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor='lightgray', alpha=0.8))

        # Предсказание для всех примеров
        ax.text(formula_x, 3.5, 'Предсказания:', fontsize=12, fontweight='bold')
        names = ['Alice', 'Bob', 'Charlie', 'Diana']
        true_labels = ['F', 'M', 'M', 'F']

        for i, (name, true_label) in enumerate(zip(names, true_labels)):
            pred = self.feedforward(data[i])
            pred_label = 'F' if pred > 0.5 else 'M'
            color = 'green' if pred_label == true_label else 'red'
            ax.text(formula_x, 3.1 - i*0.25, f'{name}: {pred:.3f} ({pred_label}) - true: {true_label}',
                    fontsize=10, color=color)

        # Сохранение
        filename = f'network_epoch_{epoch:04d}.png'
        filepath = os.path.join(output_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()

def main():
    # Dataset
    data = np.array([
        [-2, -1],   # Alice (F)
        [25, 6],    # Bob (M)
        [17, 4],    # Charlie (M)
        [-15, -6],  # Diana (F)
    ])
    all_y_trues = np.array([1, 0, 0, 1])  # F=1, M=0

    print("🧠 Обучение нейронной сети с сохранением диаграмм каждые 100 эпох...")
    print("=" * 70)

    # Create output directory
    output_dir = '../../../network_architecture'
    os.makedirs(output_dir, exist_ok=True)

    # Train network
    network = SimpleNeuralNetwork()

    print("Начальные веса:")
    print(f"w1={network.w1:.3f}, w2={network.w2:.3f}, w3={network.w3:.3f}")
    print(f"w4={network.w4:.3f}, w5={network.w5:.3f}, w6={network.w6:.3f}")
    print(f"b1={network.b1:.3f}, b2={network.b2:.3f}, b3={network.b3:.3f}")
    print()

    # Train with diagram saving
    network.train(data, all_y_trues, epochs=2000, learn_rate=0.1,
                  save_interval=100, output_dir=output_dir)

    print(f"\n🎯 Обучение завершено!")
    print(f"Финальные веса:")
    print(f"w1={network.w1:.3f}, w2={network.w2:.3f}, w3={network.w3:.3f}")
    print(f"w4={network.w4:.3f}, w5={network.w5:.3f}, w6={network.w6:.3f}")
    print(f"b1={network.b1:.3f}, b2={network.b2:.3f}, b3={network.b3:.3f}")

    print(f"\n📊 Диаграммы сохранены в папке '{output_dir}/'")
    print(f"Всего создано {len([f for f in os.listdir(output_dir) if f.endswith('.png')])} изображений")

if __name__ == "__main__":
    main()