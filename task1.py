import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt

def objective(vars):
    """Целевая функция f(x,y,z) = x + y - z/3"""
    x, y, z = vars
    return -(x + y - z/3)  # минус, так как minimize ищет минимум

def constraint1(vars):
    """Ограничение 1: x + 2y + 3z = 2"""
    x, y, z = vars
    return x + 2*y + 3*z - 2

def constraint2(vars):
    """Ограничение 2: x² + y² + z² = 1"""
    x, y, z = vars
    return x**2 + y**2 + z**2 - 1

# Определяем ограничения для scipy
constraints = [
    {'type': 'eq', 'fun': constraint1},
    {'type': 'eq', 'fun': constraint2}
]

# Начальная точка (важно выбрать разумную!)
# Попробуем точку, которая примерно удовлетворяет ограничениям
x0 = [0.5, 0.5, 0.0]

print("=== РЕШЕНИЕ ЗАДАЧИ ОПТИМИЗАЦИИ ===")
print(f"Целевая функция: f(x,y,z) = x + y - z/3 → max")
print(f"Ограничения:")
print(f"  x + 2y + 3z = 2")
print(f"  x² + y² + z² = 1")
print(f"\nНачальная точка: {x0}")

# Решаем задачу оптимизации
result = minimize(objective, x0, method='SLSQP', constraints=constraints)

if result.success:
    x_opt, y_opt, z_opt = result.x
    f_max = -result.fun  # возвращаем обратно знак

    print(f"\n=== РЕЗУЛЬТАТ ===")
    print(f"Оптимальная точка: x* = {x_opt:.6f}, y* = {y_opt:.6f}, z* = {z_opt:.6f}")
    print(f"Максимальное значение: f* = {f_max:.6f}")

    # Проверяем ограничения
    print(f"\n=== ПРОВЕРКА ОГРАНИЧЕНИЙ ===")
    check1 = x_opt + 2*y_opt + 3*z_opt
    check2 = x_opt**2 + y_opt**2 + z_opt**2
    print(f"x + 2y + 3z = {check1:.8f} (должно быть 2)")
    print(f"x² + y² + z² = {check2:.8f} (должно быть 1)")

    # Вычисляем множители Лагранжа приближенно
    print(f"\n=== ДОПОЛНИТЕЛЬНАЯ ИНФОРМАЦИЯ ===")
    print(f"Градиент целевой функции в оптимуме: ∇f = (1, 1, -1/3)")
    print(f"Это должно быть равно λ∇h₁ + μ∇h₂")

else:
    print("Не удалось найти решение!")
    print(f"Причина: {result.message}")

# Альтернативное решение через систему уравнений
print(f"\n" + "="*50)
print("=== АЛЬТЕРНАТИВНЫЙ ПОДХОД: СИСТЕМА УРАВНЕНИЙ ===")

from scipy.optimize import fsolve

def lagrange_system(vars):
    """Система уравнений KKT"""
    x, y, z, lam, mu = vars

    # Условия стационарности
    eq1 = 1 + lam + 2*mu*x           # ∂L/∂x = 0
    eq2 = 1 + 2*lam + 2*mu*y         # ∂L/∂y = 0
    eq3 = -1/3 + 3*lam + 2*mu*z      # ∂L/∂z = 0

    # Ограничения
    eq4 = x + 2*y + 3*z - 2          # h₁ = 0
    eq5 = x**2 + y**2 + z**2 - 1     # h₂ = 0

    return [eq1, eq2, eq3, eq4, eq5]

# Начальное приближение [x, y, z, λ, μ]
initial_guess = [0.5, 0.5, 0.0, -0.5, -0.5]

solution = fsolve(lagrange_system, initial_guess)
x_sol, y_sol, z_sol, lambda_sol, mu_sol = solution

print(f"Решение системы KKT:")
print(f"x = {x_sol:.6f}, y = {y_sol:.6f}, z = {z_sol:.6f}")
print(f"λ = {lambda_sol:.6f}, μ = {mu_sol:.6f}")

# Проверяем решение
residuals = lagrange_system(solution)
print(f"\nНевязки системы: {[f'{r:.8f}' for r in residuals]}")

f_value = x_sol + y_sol - z_sol/3
print(f"Значение целевой функции: f = {f_value:.6f}")

print(f"\n" + "="*50)
print("ВЫВОДЫ:")
print("1. Численные методы дают быстрое решение")
print("2. Можно решать как задачу оптимизации, так и систему KKT")
print("3. Важно проверять ограничения и сходимость")