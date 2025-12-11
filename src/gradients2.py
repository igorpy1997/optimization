import numpy as np
import matplotlib.pyplot as plt

def stochastic_gradient_descent(X, y, theta, lr=0.01, epochs=100):
    """
    Стохастический градиентный спуск с подробным логированием
    """
    m = len(y)
    loss_history = []
    theta_history = []

    print(f"Начинаем SGD с learning rate = {lr}, epochs = {epochs}")
    print(f"Начальные параметры theta: {theta.flatten()}")
    print("-" * 60)

    for epoch in range(epochs):
        epoch_loss = 0

        # Перемешиваем данные для каждой эпохи
        indices = np.random.permutation(m)
        X_shuffled = X[indices]
        y_shuffled = y[indices]

        for i in range(m):
            # Берем один пример
            x_i = X_shuffled[i:i+1]  # форма (1, features)
            y_i = y_shuffled[i:i+1]  # форма (1, 1)

            # Прогноз для одного примера
            prediction = x_i @ theta

            # Ошибка для одного примера
            error = prediction - y_i
            loss_i = 0.5 * (error ** 2)
            epoch_loss += loss_i[0, 0]

            # Градиент для одного примера
            gradient = x_i.T @ error

            # Обновление параметров
            theta -= lr * gradient

            # Логирование каждого обновления (только для первых нескольких эпох)
            if epoch < 3:  # логируем подробно только первые 3 эпохи
                print(f"  Эпоха {epoch+1}, пример {i+1}:")
                print(f"    x_i: {x_i.flatten()}")
                print(f"    y_i: {y_i.flatten()[0]:.3f}")
                print(f"    prediction: {prediction.flatten()[0]:.3f}")
                print(f"    error: {error.flatten()[0]:.3f}")
                print(f"    gradient: {gradient.flatten()}")
                print(f"    новый theta: {theta.flatten()}")
                print(f"    loss для примера: {loss_i[0, 0]:.6f}")
                print()

        # Считаем общую ошибку на всей выборке
        predictions_all = X @ theta
        total_loss = (1 / (2 * m)) * np.sum((predictions_all - y) ** 2)
        loss_history.append(total_loss)
        theta_history.append(theta.copy())

        # Логирование эпохи
        print(f"ЭПОХА {epoch+1}/{epochs} завершена:")
        print(f"  Theta: [{theta[0,0]:.6f}, {theta[1,0]:.6f}]")
        print(f"  Общая loss на выборке: {total_loss:.6f}")
        print(f"  Средняя loss за эпоху: {epoch_loss/m:.6f}")
        print("-" * 40)

    return theta, loss_history, theta_history

def plot_results(loss_history, theta_history, X, y, theta_final):
    """
    Визуализация результатов
    """
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))

    # График потерь
    ax1.plot(loss_history)
    ax1.set_title('Loss по эпохам')
    ax1.set_xlabel('Эпоха')
    ax1.set_ylabel('Loss')
    ax1.grid(True)

    # Эволюция параметров
    theta_hist = np.array(theta_history)
    ax2.plot(theta_hist[:, 0, 0], label='θ₀ (bias)')
    ax2.plot(theta_hist[:, 1, 0], label='θ₁ (slope)')
    ax2.set_title('Эволюция параметров')
    ax2.set_xlabel('Эпоха')
    ax2.set_ylabel('Значение параметра')
    ax2.legend()
    ax2.grid(True)

    # Данные и финальная прямая
    x_vals = X[:, 1]  # исходные x без bias
    y_vals = y.flatten()

    ax3.scatter(x_vals, y_vals, color='blue', label='Данные')
    x_line = np.linspace(min(x_vals), max(x_vals), 100)
    y_line = theta_final[0, 0] + theta_final[1, 0] * x_line
    ax3.plot(x_line, y_line, color='red', label=f'y = {theta_final[0,0]:.3f} + {theta_final[1,0]:.3f}x')
    ax3.set_title('Финальная модель')
    ax3.set_xlabel('x')
    ax3.set_ylabel('y')
    ax3.legend()
    ax3.grid(True)

    # Траектория в пространстве параметров
    ax4.plot(theta_hist[:, 0, 0], theta_hist[:, 1, 0], 'o-', alpha=0.7)
    ax4.set_title('Траектория в пространстве параметров')
    ax4.set_xlabel('θ₀ (bias)')
    ax4.set_ylabel('θ₁ (slope)')
    ax4.grid(True)

    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/sgd_results.png', dpi=300, bbox_inches='tight')
    plt.show()

# Основной код
if __name__ == "__main__":
    # Те же данные что и у тебя
    x = np.array([1, 2, 3, 4, 5])
    y = np.array([3, 4, 2, 5, 6])

    # Подготовка данных
    X = np.column_stack((np.ones(len(x)), x))  # добавляем столбец единиц для bias
    y = y.reshape(-1, 1)

    print("Исходные данные:")
    print("X (с bias столбцом):")
    print(X)
    print("\ny:")
    print(y.flatten())
    print("\n" + "="*60)

    # Инициализация параметров
    theta_init = np.zeros((2, 1))

    # Запуск SGD
    theta_final, loss_history, theta_history = stochastic_gradient_descent(
        X, y, theta_init, lr=0.01, epochs=20
    )

    print("\n" + "="*60)
    print("ФИНАЛЬНЫЕ РЕЗУЛЬТАТЫ:")
    print(f"Финальные параметры: θ₀ = {theta_final[0,0]:.6f}, θ₁ = {theta_final[1,0]:.6f}")
    print(f"Финальная loss: {loss_history[-1]:.6f}")
    print(f"Уравнение прямой: y = {theta_final[0,0]:.3f} + {theta_final[1,0]:.3f}x")

    # Визуализация
    plot_results(loss_history, theta_history, X, y, theta_final)

    print(f"\nГрафики сохранены в outputs/sgd_results.png")