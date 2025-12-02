from typing import Any

import numpy as np
from numpy import float64

def generate_particles(
    num_particles: int,
    dimensions: int,
    bounds: tuple[float, float]
) -> np.ndarray:
    """
    Gera posições iniciais para as partículas dentro dos limites especificados.

    :param num_particles: Número de partículas a serem geradas
    :param dimensions: Número de dimensões para cada partícula
    :param bounds: Tupla de (limite_inferior, limite_superior) para cada dimensão
    :return: Array Numpy de formato (num_particles, dimensions) com as posições iniciais
    """
    lower, upper = bounds
    # Gera números aleatórios entre 0 e 1 e ajusta para a escala dos limites (lower a upper)
    particles: np.ndarray = np.random.rand(num_particles, dimensions) * (upper - lower) + lower
    
    return particles


def calculate_speed(
    particles: np.ndarray, 
    velocities: np.ndarray, 
    p_best: np.ndarray,
    g_best: np.ndarray,
    w: float,
    c1: float,
    c2: float
) -> np.ndarray:
    """
    Calcula a velocidade das partículas baseada na inércia e nos componentes cognitivo e social.

    :param particles: Array Numpy com posições atuais das partículas
    :param velocities: Velocidades atuais
    :param p_best: Melhores posições pessoais (Personal Best)
    :param g_best: Melhor posição global (Global Best)
    :param w: Peso de inércia
    :param c1: Coeficiente cognitivo
    :param c2: Coeficiente social
    :return: Array Numpy com as novas velocidades calculadas
    """

    dimensions: int = len(particles[0])  # pyright: ignore[reportAny]

    # Gera matrizes aleatórias r1 e r2 (aleatoriedade para cada partícula e cada dimensão)
    r1: np.ndarray = np.random.rand(len(particles), dimensions)
    r2: np.ndarray = np.random.rand(len(particles), dimensions)

    cognitive_component = c1 * r1 * (p_best - particles)
    social_component = c2 * r2 * (g_best - particles)
    new_velocities = w * velocities + cognitive_component + social_component

    return new_velocities


def rastrigin(X: float64, Y: float64, A: float = 10) -> float64: 
    """
    Calcula a função de Rastrigin para coordenadas X e Y.
    F(x) = A*n + sum(x^2 - A*cos(2*pi*x))
    OBS: Esta implementação específica espera 2 dimensões.
    """
    n = 2

    # Aplica a fórmula da função Rastrigin
    Z: float64 = A * n + (X**2 - A * np.cos(2 * np.pi * X)) + (Y**2 - A * np.cos(2 * np.pi * Y))
    
    return Z


def PSO(func, num_particles, dimensions, bounds, iterations, w, c1, c2):
    """
    Algoritmo de Otimização por Enxame de Partículas (PSO).

    :param func: A função objetivo a ser minimizada
    :param num_particles: Número de partículas no enxame
    :param dimensions: Número de dimensões de cada partícula
    :param bounds: Tupla (limite_inferior, limite_superior)
    :param iterations: Número de iterações para rodar o algoritmo
    :param w: Peso de inércia
    :param c1: Coeficiente cognitivo
    :param c2: Coeficiente social
    :return: Melhor posição encontrada e o valor da função nessa posição
    """

    # Inicializa partículas e velocidades (começando com velocidade zero)
    particles = generate_particles(num_particles, dimensions, bounds)
    velocities = np.zeros_like(particles)

    # Inicializa as melhores posições pessoais (p_best) e seus valores
    p_best = particles.copy()
    # O *pos desempacota o vetor para passar como argumentos (X, Y) para a função
    p_best_values = np.array([func(*pos) for pos in particles])

    # Inicializa a melhor posição global (g_best) e seu valor
    g_best_index = np.argmin(p_best_values)
    g_best = p_best[g_best_index]

    for _ in range(iterations):
        # Atualiza velocidades
        velocities = calculate_speed(particles, velocities, p_best, g_best, w, c1, c2)

        # Atualiza posições
        particles += velocities

        # Aplica os limites (impede que as partículas saiam do espaço de busca)
        particles = np.clip(particles, bounds[0], bounds[1])

        # Atualiza os melhores pessoais (p_best)
        current_values = np.array([func(*pos) for pos in particles])
        better_mask = (
            current_values < p_best_values
        )  # Onde a nova posição é melhor que a antiga?
        p_best[better_mask] = particles[better_mask]
        p_best_values[better_mask] = current_values[better_mask]

        # Atualiza o melhor global (g_best)
        g_best_index = np.argmin(p_best_values)
        g_best = p_best[g_best_index]

    # Retorna o vetor da melhor posição e o valor da função (custo)
    return g_best, func(*g_best)
