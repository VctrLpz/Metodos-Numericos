import numpy as np
import matplotlib.pyplot as plt
import time

def f(r):
    """Función del bono: f(r) = valor presente - precio"""
    return 50 * ((1 - (1 + r)**-5) / r) + 1000 * (1 + r)**-5 - 950

def df(r):
    """Derivada de la función f(r)"""
    return -50 * ((1 - (1 + r)**-5) / r**2) + 50 * (5 * (1 + r)**-6) / r - 5000 * (1 + r)**-6

# Método de Bisección
def bisection_method(a, b, tol=1e-6, max_iter=100):
    start_time = time.time()
    iterations = []
    
    if f(a) * f(b) >= 0:
        return None, "El método de bisección no es aplicable"
    
    for i in range(max_iter):
        c = (a + b) / 2
        iterations.append((i, c, abs(b - a)))
        
        if abs(b - a) < tol or abs(f(c)) < tol:
            break
            
        if f(c) * f(a) < 0:
            b = c
        else:
            a = c
    
    execution_time = time.time() - start_time
    return c, iterations, execution_time

# Método de Newton-Raphson
def newton_raphson(x0, tol=1e-6, max_iter=100):
    start_time = time.time()
    iterations = []
    x = x0
    
    for i in range(max_iter):
        fx = f(x)
        dfx = df(x)
        
        if abs(dfx) < 1e-10:
            return None, "Derivada cercana a cero"
        
        x_new = x - fx / dfx
        iterations.append((i, x_new, abs(x_new - x)))
        
        if abs(x_new - x) < tol or abs(f(x_new)) < tol:
            x = x_new
            break
            
        x = x_new
    
    execution_time = time.time() - start_time
    return x, iterations, execution_time

# Parámetros iniciales
a, b = 0.05, 0.10  # Intervalo para bisección
x0 = 0.07          # Valor inicial para Newton

# Aplicar métodos
result_bisec, iter_bisec, time_bisec = bisection_method(a, b)
result_newton, iter_newton, time_newton = newton_raphson(x0)

# Resultados
print("MÉTODO DE BISECCIÓN:")
print(f"Raíz aproximada: {result_bisec:.6f}")
print(f"Tiempo de ejecución: {time_bisec:.6f} segundos")
print(f"Iteraciones: {len(iter_bisec)}")

print("\nMÉTODO DE NEWTON-RAPHSON:")
print(f"Raíz aproximada: {result_newton:.6f}")
print(f"Tiempo de ejecución: {time_newton:.6f} segundos")
print(f"Iteraciones: {len(iter_newton)}")


# Gráfico comparativo
iterations_bisec = [it[0] for it in iter_bisec]
error_bisec = [it[2] for it in iter_bisec]

iterations_newton = [it[0] for it in iter_newton]
error_newton = [it[2] for it in iter_newton]

plt.figure(figsize=(10, 6))
plt.plot(iterations_bisec, error_bisec, 'bo-', label='Bisección')
plt.plot(iterations_newton, error_newton, 'ro-', label='Newton-Raphson')
plt.xlabel('Iteraciones')
plt.ylabel('Error absoluto')
plt.title('Comparación de Convergencia')
plt.legend()
plt.grid(True)
plt.yscale('log')
plt.savefig('convergencia.png')
plt.show()