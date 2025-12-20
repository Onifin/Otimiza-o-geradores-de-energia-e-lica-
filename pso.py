from typing import Any

import numpy as np
from numpy import float64
import matplotlib.pyplot as plt

from utils import plot_contour_with_particles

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


def check_collision_square(pos_a, pos_b, side_limit):
    """
    Verifica se pos_b está dentro de um quadrado centrado em pos_a.
    
    :param pos_a: Posição da partícula A (centro do quadrado)
    :param pos_b: Posição da partícula B (a que estamos testando)
    :param side_limit: A metade do lado do quadrado (distância do centro até a borda)
    
    Usa < (estrito) para que partículas exatamente na borda NÃO sejam consideradas em conflito.
    """
    
    # 1. Calcula a distância absoluta em cada eixo separadamente
    # Ex: diff = [distancia_X, distancia_Y]
    diff = np.abs(pos_a - pos_b)
    
    return np.all(diff < side_limit)


def check_collision_rect(pos_a, pos_b, side_limit_horizontal, side_limit_vertical):
    """
    Verifica se pos_b está dentro de um retângulo centrado em pos_a.
    
    :param pos_a: Posição da partícula A (centro do retângulo) [x, y]
    :param pos_b: Posição da partícula B (a que estamos testando) [x, y]
    :param side_limit_horizontal: Metade da largura (limite no eixo X)
    :param side_limit_vertical: Metade da altura (limite no eixo Y)
    
    Retorna True se estiver dentro do retângulo (exclusivo nas bordas).
    """
    
    diff = np.abs(pos_a - pos_b)
    
    limits = np.array([side_limit_horizontal, side_limit_vertical])
    
    return np.all(diff < limits)


def euclidean_distance(pos_a, pos_b):
    return np.sqrt(np.sum((pos_a - pos_b) ** 2))


def _find_free_vertex_cascade(
    starting_pos: np.ndarray,
    accepted_positions: np.ndarray,
    bounds: tuple[float, float],
    side_limit: float,
    preferred_direction: np.ndarray | None = None,
    visited: set | None = None,
) -> np.ndarray | None:
    """Busca em cascata por um vértice livre.
    
    Primeiro tenta os vértices da posição inicial. Se todos estiverem ocupados,
    tenta os vértices das partículas que estão ocupando esses  vértices(recursivo).
    
    Usa 'visited' para evitar loops infinitos.
    """
    if visited is None:
        visited = set()
    
    # Marca esta posição como visitada (usando tuple para ser hashável)
    pos_key = tuple(starting_pos.round(6))
    if pos_key in visited:
        return None
    visited.add(pos_key)
    
    dim = starting_pos.shape[0]
    
    from itertools import product
    all_directions = list(product([-1.0, 1.0], repeat=dim))
    
    # Se há uma direção preferida, coloca ela primeiro
    if preferred_direction is not None:
        pref_tuple = tuple(preferred_direction)
        if pref_tuple in all_directions:
            all_directions.remove(pref_tuple)
            all_directions.insert(0, pref_tuple)
    else:
        np.random.shuffle(all_directions)
    
    # Primeiro, tenta encontrar um vértice livre diretamente
    blocking_positions = []  # Guarda as posições que bloqueiam cada vértice
    
    for direction in all_directions:
        vertex = starting_pos + np.array(direction) * side_limit
        vertex = np.clip(vertex, bounds[0], bounds[1])
        
        # Verifica se esse vértice conflita com alguma posição aceita
        blocker = None
        for other_pos in accepted_positions:
            if check_collision_square(other_pos, vertex, side_limit):
                blocker = other_pos
                break
        
        if blocker is None:
            return vertex  # Encontrou um vértice livre!
        else:
            blocking_positions.append(blocker)
    
    # Nenhum vértice livre: tenta em cascata a partir das posições bloqueadoras
    for blocker in blocking_positions:
        result = _find_free_vertex_cascade(
            blocker, accepted_positions, bounds, side_limit, None, visited
        )
        if result is not None:
            return result
    
    return None  # Não encontrou nenhum vértice livre em toda a cascata


def resolve_conflict_push_out_to_closest_vertex(
    candidate_idx: int,
    particles: np.ndarray,
    accepted_positions: np.ndarray,
    bounds: tuple[float, float],
    side_limit: float,
) -> None:
    """Empurra a partícula para o vértice mais próximo que esteja livre.

    Primeiro tenta o vértice na direção do candidato. Se estiver ocupado,
    tenta os outros vértices. Se todos estiverem ocupados, busca em cascata
    pelos vértices das partículas bloqueadoras.
    """

    if accepted_positions.size == 0:
        return

    candidate = particles[candidate_idx].copy()

    for acc_pos in accepted_positions:
        if check_collision_square(acc_pos, candidate, side_limit):
            # Direção preferida: para onde o candidato já está em relação ao centro
            direction = candidate - acc_pos
            if not np.any(direction):
                direction = np.random.uniform(-1.0, 1.0, size=candidate.shape)
            preferred = np.sign(direction)
            
            # Tenta encontrar um vértice livre (com busca em cascata)
            free_vertex = _find_free_vertex_cascade(
                acc_pos, accepted_positions, bounds, side_limit, preferred
            )
            
            if free_vertex is not None:
                candidate = free_vertex

    candidate = np.clip(candidate, bounds[0], bounds[1])
    particles[candidate_idx] = candidate


def resolve_conflict_push_out_to_random_vertex(
    candidate_idx: int,
    particles: np.ndarray,
    accepted_positions: np.ndarray,
    bounds: tuple[float, float],
    side_limit: float,
) -> None:
    """Empurra a partícula para um vértice aleatório livre do quadrado.

    Escolhe aleatoriamente entre os vértices que não conflitam com nenhuma
    posição já aceita. Se todos estiverem ocupados, busca em cascata
    pelos vértices das partículas bloqueadoras.
    """

    if accepted_positions.size == 0:
        return

    candidate = particles[candidate_idx].copy()

    for acc_pos in accepted_positions:
        if check_collision_square(acc_pos, candidate, side_limit):
            # Tenta encontrar um vértice livre (sem direção preferida = aleatório)
            free_vertex = _find_free_vertex_cascade(
                acc_pos, accepted_positions, bounds, side_limit, None
            )
            
            if free_vertex is not None:
                candidate = free_vertex

    candidate = np.clip(candidate, bounds[0], bounds[1])
    particles[candidate_idx] = candidate


CONFLICT_RESOLVERS: dict[str, Any] = {
    "push_out_closest_vertex": resolve_conflict_push_out_to_closest_vertex,
    "push_out_random_vertex": resolve_conflict_push_out_to_random_vertex
}


def dynamic_function_PSO(func, particle_positions, particle_index, c3, master_particle=None, c_master=0.0):
    
    def modified_func(particle):
        fixed_part = func(*particle)
        dynamic_part = 0.0

        for i, element in enumerate(particle_positions):
            if i != particle_index:
                dynamic_part -= euclidean_distance(particle, element)
        
        # Penalização por distância da partícula mestra
        master_penalty = 0.0
        if master_particle is not None and c_master != 0.0:
            master_penalty = -c_master * euclidean_distance(particle, master_particle)
        
        return fixed_part + c3 * dynamic_part + master_penalty
        
    return modified_func


def restrict_dynamic_PSO(
    func: Any,
    num_particles_start: int,
    num_particles_end: int,
    dimensions: int,
    bounds: tuple[float, float],
    iterations: int,
    w_start: float,
    w_end: float,
    c1: float,
    c2: float,
    c3_start: float,
    c3_end: float,
    side_limit: float,
    exploration_iterations: int = 0,
    exploration_relocate_ratio: float = 0.3,
    master_particle: np.ndarray | list | None = None,
    c_master: float = 0.0,
    conflict_strategy: str = "push_out_random_vertex",
) -> tuple[np.ndarray, float64, np.ndarray]:
    
    # Converte master_particle para numpy array se fornecido
    master_pos = np.array(master_particle) if master_particle is not None else None
    
    resolver = CONFLICT_RESOLVERS.get(conflict_strategy)

    particles = generate_particles(num_particles_start, dimensions, bounds)
    velocities = np.zeros_like(particles)
    p_best = particles.copy()

    dynamic_funcs = [dynamic_function_PSO(func, particles, i, c3_start, master_pos, c_master) for i in range(len(particles))]
    p_best_values = np.array([dynamic_funcs[i](p_best[i]) for i in range(len(particles))])

    g_best_index = np.argmax(p_best_values)
    g_best = p_best[g_best_index]

    plt.ion()
    fig, ax = plt.subplots(figsize=(8, 6))

    for it in range(iterations):
        # Calcula o peso de inércia atual (crescente linear de w_start até w_end)
        w = w_start + (w_end - w_start) * (it / (iterations - 1)) if iterations > 1 else w_start
        # Calcula o coeficiente c3 atual (crescente linear de c3_start até c3_end)
        c3 = c3_start + (c3_end - c3_start) * (it / (iterations - 1)) if iterations > 1 else c3_start
        
        # Calcula o número de partículas para esta iteração (decrescente linear)
        target_num_particles = int(num_particles_start - (num_particles_start - num_particles_end) * (it / (iterations - 1))) if iterations > 1 else num_particles_start
        
        # Remove partículas mais distantes do g_best se necessário
        if len(particles) > target_num_particles:
            distances = np.array([euclidean_distance(p, g_best) for p in particles])
            # Índices das partículas mais próximas do g_best (manter)
            keep_indices = np.argsort(distances)[:target_num_particles]
            particles = particles[keep_indices]
            velocities = velocities[keep_indices]
            p_best = p_best[keep_indices]
            p_best_values = p_best_values[keep_indices]
        
        velocities = calculate_speed(particles, velocities, p_best, g_best, w, c1, c2)
        particles += velocities
        particles = np.clip(particles, bounds[0], bounds[1])

        dynamic_funcs = [dynamic_function_PSO(func, particles, i, c3, master_pos, c_master) for i in range(len(particles))]
        current_values = np.array([dynamic_funcs[i](pos) for i, pos in enumerate(particles)])

        better_mask = current_values > p_best_values
        p_best[better_mask] = particles[better_mask]
        p_best_values[better_mask] = current_values[better_mask]

        g_best_index = np.argmax(p_best_values)
        g_best = p_best[g_best_index]

        # --- FASE DE EXPLORAÇÃO ---
        # Realoca as piores partículas para posições aleatórias
        if it < exploration_iterations:
            num_to_relocate = int(len(particles) * exploration_relocate_ratio)
            if num_to_relocate > 0:
                # Identifica as piores partículas (menores valores)
                worst_indices = np.argsort(current_values)[:num_to_relocate]
                # Gera novas posições aleatórias para as piores partículas
                new_positions = generate_particles(num_to_relocate, dimensions, bounds)
                particles[worst_indices] = new_positions
                # Reseta velocidades das partículas realocadas
                velocities[worst_indices] = np.zeros((num_to_relocate, dimensions))
                # Atualiza p_best das partículas realocadas
                p_best[worst_indices] = new_positions
                # Recalcula valores das novas posições
                for i, idx in enumerate(worst_indices):
                    dynamic_func = dynamic_function_PSO(func, particles, idx, c3, master_pos, c_master)
                    p_best_values[idx] = dynamic_func(particles[idx])

        # --- CORREÇÃO NA LÓGICA GULOSA ---
        order = np.argsort(current_values)[::-1]
        accepted_indices: list[int] = []
        accepted_positions: list[np.ndarray] = []

        for idx in order:
            candidate = particles[idx]  # Pega posição atual

            if not accepted_positions:
                accepted_indices.append(idx)
                accepted_positions.append(candidate.copy())
                continue

            # Loop de múltiplas tentativas para garantir que a posição final
            # não conflita com NENHUMA partícula já aceita
            max_attempts = 10
            for attempt in range(max_attempts):
                in_conflict = any(
                    check_collision_square(acc_pos, candidate, side_limit)
                    for acc_pos in accepted_positions
                )

                if not in_conflict:
                    break  # Posição válida, sai do loop

                # Resolve o conflito (move a partícula no array original)
                resolver(
                    idx,
                    particles,
                    np.asarray(accepted_positions),
                    bounds,
                    side_limit,
                )
                # Atualiza a variável 'candidate' com a NOVA posição movida
                candidate = particles[idx]

            # SEMPRE adiciona à lista de aceitos (seja original ou movida)
            # para que as próximas (piores) respeitem esta posição.
            accepted_indices.append(idx)
            accepted_positions.append(candidate.copy())

        fig, ax = plot_contour_with_particles(
            func=func,
            x_range=bounds,
            y_range=bounds,
            num_points=100,
            pontos_avaliados=particles,
            ax=ax,
            add_colorbar=(it == 0),
            iter_num=it,
            master_particle=master_pos,
        )

        fig.canvas.draw()
        plt.pause(0.01) # Reduzi um pouco o tempo para fluir melhor

    plt.ioff()
    plt.show()

    return g_best, particles