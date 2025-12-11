import numpy as np

def batch_gradient_descent(X, y, theta, lr=0.01, epochs=100):
    m = len(y)

    for i in range(epochs):
        # Обчислюємо прогноз
        print("X ->:", X)
        predictions = X @ theta
        print("Predictions:", predictions)

        # Обчислюємо втрати (MSE)
        loss = (1 / (2 * m)) * np.sum((predictions - y) ** 2)

        # Градієнти
        gradients = (1 / m) * X.T @ (predictions - y)
        print("Gradients", gradients)

        # Оновлюємо параметри
        theta -= lr * gradients

        # Виводимо інформацію
        print(f"Ітерація {i+1}/{epochs}")
        print(f"Theta:\n{theta}")
        print(f"Loss: {loss}\n")

    return theta


x = np.array([1, 2, 3, 4, 5])
y = np.array([3, 4, 2, 5, 6])

X = np.column_stack((np.ones(len(x)), x))


print(X[0])
theta_init = np.zeros((2, 1))
y = y.reshape(-1, 1)

theta_final = batch_gradient_descent(X, y, theta_init, lr=0.01, epochs=10)

