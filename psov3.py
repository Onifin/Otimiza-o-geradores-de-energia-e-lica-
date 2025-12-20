from typing import Any

import numpy as np
import matplotlib.pyplot as plt

from typing import Any
from itertools import product

from utils import plot_3d_surface, plot_contour_with_particles
from matplotlib.patches import Rectangle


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
    side_limits: tuple[float, float], # MUDOU: Agora recebe (x_lim, y_lim)
    preferred_direction: np.ndarray | None = None,
    visited: set | None = None,
) -> np.ndarray | None:
    
    if visited is None:
        visited = set()
    
    pos_key = tuple(starting_pos.round(6))
    if pos_key in visited:
        return None
    visited.add(pos_key)
    
    dim = starting_pos.shape[0]
    
    # Gera combinações de sinais: [-1, -1], [-1, 1], [1, -1], [1, 1]
    all_directions = list(product([-1.0, 1.0], repeat=dim))
    
    if preferred_direction is not None:
        pref_tuple = tuple(preferred_direction)
        if pref_tuple in all_directions:
            all_directions.remove(pref_tuple)
            all_directions.insert(0, pref_tuple)
    else:
        np.random.shuffle(all_directions)
    
    blocking_positions = []
    
    # Converta side_limits para array numpy para permitir multiplicação direta
    limits_arr = np.array(side_limits) 
    
    # Fator de segurança para evitar problemas de precisão numérica
    # Garante que o vértice fique ligeiramente fora da zona de exclusão
    SAFETY_FACTOR = 1.001

    for direction in all_directions:
        # MUDANÇA CRÍTICA AQUI:
        # Multiplica a direção (ex: [1, -1]) pelos limites (ex: [4, 1])
        # Resultado do offset: [4, -1]. Isso respeita a forma do retângulo.
        # O SAFETY_FACTOR garante que o vértice não fique exatamente na borda
        offset = np.array(direction) * limits_arr * SAFETY_FACTOR
        
        vertex = starting_pos + offset
        vertex = np.clip(vertex, bounds[0], bounds[1])
        
        blocker = None
        for other_pos in accepted_positions:
            # Usa a verificação retangular criada anteriormente
            if check_collision_rect(other_pos, vertex, side_limits[0], side_limits[1]):
                blocker = other_pos
                break
        
        if blocker is None:
            return vertex
        else:
            blocking_positions.append(blocker)
    
    # Recursão: passa os side_limits adiante
    for blocker in blocking_positions:
        result = _find_free_vertex_cascade(
            blocker, accepted_positions, bounds, side_limits, None, visited
        )
        if result is not None:
            return result
    
    return None


def _find_free_edge_by_cost(
    starting_pos: np.ndarray,
    accepted_positions: np.ndarray,
    bounds: tuple[float, float],
    side_limits: tuple[float, float],
    func: Any,
    visited: set | None = None,
) -> np.ndarray | None:
    """
    Encontra uma posição livre empurrando a partícula para uma das bordas (não vértices).
    A borda escolhida é aquela com menor custo (maior valor da função objetivo).
    
    As 4 bordas possíveis são:
    - Direita: (+lim_h, 0)
    - Esquerda: (-lim_h, 0)
    - Cima: (0, +lim_v)
    - Baixo: (0, -lim_v)
    
    :param starting_pos: Posição da partícula bloqueadora (centro da zona de exclusão)
    :param accepted_positions: Posições já aceitas
    :param bounds: Limites do espaço de busca
    :param side_limits: Tupla (lim_horizontal, lim_vertical)
    :param func: Função objetivo para avaliar o custo
    :param visited: Conjunto de posições já visitadas (evita loops)
    :return: Posição livre ou None se não encontrar
    """
    
    if visited is None:
        visited = set()
    
    pos_key = tuple(starting_pos.round(6))
    if pos_key in visited:
        return None
    visited.add(pos_key)
    
    lim_h, lim_v = side_limits
    SAFETY_FACTOR = 1.001
    
    # Define as 4 direções de borda (apenas um eixo por vez)
    # Formato: (offset_x, offset_y)
    edge_directions = [
        (lim_h * SAFETY_FACTOR, 0),   # Direita
        (-lim_h * SAFETY_FACTOR, 0),  # Esquerda
        (0, lim_v * SAFETY_FACTOR),   # Cima
        (0, -lim_v * SAFETY_FACTOR),  # Baixo
    ]
    
    # Lista de candidatos válidos (sem colisão) com seus custos
    valid_candidates: list[tuple[np.ndarray, float]] = []
    blocking_positions: list[np.ndarray] = []
    
    for offset in edge_directions:
        candidate = starting_pos + np.array(offset)
        candidate = np.clip(candidate, bounds[0], bounds[1])
        
        # Verifica colisão com posições aceitas
        blocker = None
        for other_pos in accepted_positions:
            if check_collision_rect(other_pos, candidate, lim_h, lim_v):
                blocker = other_pos
                break
        
        if blocker is None:
            # Candidato válido - calcula o custo (valor da função objetivo)
            cost = func(*candidate)
            valid_candidates.append((candidate.copy(), cost))
        else:
            if blocker is not None and tuple(blocker.round(6)) not in visited:
                blocking_positions.append(blocker)
    
    # Se encontrou candidatos válidos, retorna o de maior valor (melhor custo para maximização)
    if valid_candidates:
        # Ordena por custo decrescente (maior valor = melhor para maximização)
        valid_candidates.sort(key=lambda x: x[1], reverse=True)
        return valid_candidates[0][0]
    
    # Recursão: tenta a partir das posições bloqueadoras
    for blocker in blocking_positions:
        result = _find_free_edge_by_cost(
            blocker, accepted_positions, bounds, side_limits, func, visited
        )
        if result is not None:
            return result
    
    return None


def resolve_conflict_push_out_to_closest_vertex(
    candidate_idx: int,
    particles: np.ndarray,
    accepted_positions: np.ndarray,
    bounds: tuple[float, float],
    side_limits: tuple[float, float], # MUDOU: Recebe tupla
) -> None:
    
    if accepted_positions.size == 0:
        return

    candidate = particles[candidate_idx].copy()
    
    # Desempacota para clareza
    lim_h, lim_v = side_limits

    for acc_pos in accepted_positions:
        # 1. Checa colisão retangular
        if check_collision_rect(acc_pos, candidate, lim_h, lim_v):
            
            # A lógica de direção preferida baseada em 'sinais' continua válida
            # pois queremos saber para qual quadrante empurrar.
            direction = candidate - acc_pos
            if not np.any(direction):
                # Se estiver exatamente em cima, escolhe qualquer diagonal
                direction = np.random.uniform(-1.0, 1.0, size=candidate.shape)
            
            # np.sign pega apenas o sentido (+1 ou -1), não a magnitude.
            # Isso é perfeito, pois a magnitude será aplicada dentro do _find_free_vertex_cascade
            preferred = np.sign(direction)
            
            # 2. Chama a cascata passando os limites retangulares
            free_vertex = _find_free_vertex_cascade(
                acc_pos, accepted_positions, bounds, side_limits, preferred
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
    side_limits: tuple[float, float], # MUDOU
) -> None:

    if accepted_positions.size == 0:
        return

    candidate = particles[candidate_idx].copy()
    lim_h, lim_v = side_limits

    for acc_pos in accepted_positions:
        if check_collision_rect(acc_pos, candidate, lim_h, lim_v):
            # Chama a cascata sem direção preferida
            free_vertex = _find_free_vertex_cascade(
                acc_pos, accepted_positions, bounds, side_limits, None
            )
            
            if free_vertex is not None:
                candidate = free_vertex

    candidate = np.clip(candidate, bounds[0], bounds[1])
    particles[candidate_idx] = candidate


def resolve_conflict_push_out_to_best_edge(
    candidate_idx: int,
    particles: np.ndarray,
    accepted_positions: np.ndarray,
    bounds: tuple[float, float],
    side_limits: tuple[float, float],
    func: Any = None,
) -> None:
    """
    Resolve conflito empurrando a partícula para uma das 4 bordas (direita, esquerda, cima, baixo)
    do retângulo de exclusão. A borda escolhida é aquela onde a função objetivo tem maior valor.
    
    :param candidate_idx: Índice da partícula candidata
    :param particles: Array com todas as partículas
    :param accepted_positions: Posições já aceitas
    :param bounds: Limites do espaço de busca
    :param side_limits: Tupla (lim_horizontal, lim_vertical)
    :param func: Função objetivo para avaliar o custo de cada borda
    """
    if accepted_positions.size == 0:
        return
    
    if func is None:
        # Se não tiver função, usa o método de vértice aleatório como fallback
        resolve_conflict_push_out_to_random_vertex(
            candidate_idx, particles, accepted_positions, bounds, side_limits
        )
        return

    candidate = particles[candidate_idx].copy()
    lim_h, lim_v = side_limits

    for acc_pos in accepted_positions:
        if check_collision_rect(acc_pos, candidate, lim_h, lim_v):
            # Chama a função que encontra a melhor borda baseada no custo
            free_edge = _find_free_edge_by_cost(
                acc_pos, accepted_positions, bounds, side_limits, func
            )
            
            if free_edge is not None:
                candidate = free_edge

    candidate = np.clip(candidate, bounds[0], bounds[1])
    particles[candidate_idx] = candidate


CONFLICT_RESOLVERS: dict[str, Any] = {
    "push_out_closest_vertex": resolve_conflict_push_out_to_closest_vertex,
    "push_out_random_vertex": resolve_conflict_push_out_to_random_vertex,
    "push_out_best_edge": resolve_conflict_push_out_to_best_edge,
}


def dynamic_function_PSO(func, particle_positions, particle_index, c3, master_particle=None, c_master=0.0):
    
    # --- LÓGICA DE SELEÇÃO DA PARTÍCULA MAIS PRÓXIMA ---
    # Decidimos aqui fora se ESTA partícula (particle_index) é a que deve sofrer a penalidade.
    # Isso evita recalcular distâncias de todo o enxame a cada chamada da função objetivo.
    
    is_closest_to_master = False
    closest_particle_to_master = None
    
    if master_particle is not None and c_master != 0.0:
        # Calcula a distância de TODAS as partículas atuais até a master
        # (Assumindo que particle_positions e master_particle são arrays numpy)
        distances = np.linalg.norm(particle_positions - master_particle, axis=1)
        
        # Encontra o índice da partícula com a menor distância
        closest_index = np.argmin(distances)
        
        # Guarda a posição da partícula mais próxima da mestra
        closest_particle_to_master = particle_positions[closest_index].copy()
        
        # Verifica se a partícula atual é a escolhida
        if particle_index == closest_index:
            is_closest_to_master = True

    def modified_func(particle):
        # Valor original da função objetivo
        fixed_part = func(*particle)
        
        # Parte Dinâmica (Repulsão entre partículas - c3)
        dynamic_part = 0.0
        # Otimização: Vetorização ao invés de loop for, se possível, mas mantendo sua lógica:
        for i, element in enumerate(particle_positions):
            if i != particle_index:
                dynamic_part -= euclidean_distance(particle, element)
        
        # --- PENALIDADE DA MASTER (Condicional) ---
        master_penalty = 0.0
        
        if master_particle is not None and c_master != 0.0:
            if is_closest_to_master:
                # Se esta é a partícula mais próxima da mestra, penalidade é a distância até a mestra
                master_penalty = -c_master * euclidean_distance(particle, master_particle)
            else:
                # Caso contrário, penalidade é a distância até a partícula mais próxima da mestra
                master_penalty = -c_master * euclidean_distance(particle, closest_particle_to_master)
        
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
    side_limits: tuple[float, float], # MUDOU: Agora recebe (lim_x, lim_y)
    exploration_iterations: int = 0,
    exploration_relocate_ratio: float = 0.3,
    master_particle: np.ndarray | list | None = None,
    c_master: float = 0.0,
    conflict_strategy: str = "push_out_random_vertex",
) -> tuple[np.ndarray, np.ndarray]: # Ajustei o return hint
    
    # Converte master_particle para numpy array se fornecido
    master_pos = np.array(master_particle) if master_particle is not None else None
    
    # Assume que CONFLICT_RESOLVERS já contém as novas funções adaptadas
    resolver = CONFLICT_RESOLVERS.get(conflict_strategy)

    particles = generate_particles(num_particles_start, dimensions, bounds)
    velocities = np.zeros_like(particles)
    p_best = particles.copy()

    # Inicialização das funções dinâmicas
    dynamic_funcs = [dynamic_function_PSO(func, particles, i, c3_start, master_pos, c_master) for i in range(len(particles))]
    p_best_values = np.array([dynamic_funcs[i](p_best[i]) for i in range(len(particles))])

    g_best_index = np.argmax(p_best_values)
    g_best = p_best[g_best_index]

    plt.ion()
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Desempacota os limites para uso fácil
    lim_h, lim_v = side_limits

    for it in range(iterations):
        # --- ATUALIZAÇÃO DE PARÂMETROS ---
        progresso = it / (iterations - 1) if iterations > 1 else 1.0
        w = w_start + (w_end - w_start) * progresso
        c3 = c3_start + (c3_end - c3_start) * progresso
        
        # Redução populacional linear
        target_num_particles = int(num_particles_start - (num_particles_start - num_particles_end) * progresso)
        
        # Remove partículas se necessário
        if len(particles) > target_num_particles:
            distances = np.array([euclidean_distance(p, g_best) for p in particles])
            keep_indices = np.argsort(distances)[:target_num_particles]
            particles = particles[keep_indices]
            velocities = velocities[keep_indices]
            p_best = p_best[keep_indices]
            p_best_values = p_best_values[keep_indices]
        
        # --- MOVIMENTO PSO PADRÃO ---
        velocities = calculate_speed(particles, velocities, p_best, g_best, w, c1, c2)
        particles += velocities
        particles = np.clip(particles, bounds[0], bounds[1])

        # --- AVALIAÇÃO ---
        dynamic_funcs = [dynamic_function_PSO(func, particles, i, c3, master_pos, c_master) for i in range(len(particles))]
        current_values = np.array([dynamic_funcs[i](pos) for i, pos in enumerate(particles)])

        better_mask = current_values > p_best_values
        p_best[better_mask] = particles[better_mask]
        p_best_values[better_mask] = current_values[better_mask]

        g_best_index = np.argmax(p_best_values)
        g_best = p_best[g_best_index]

        # --- FASE DE EXPLORAÇÃO (Reset de piores) ---
        if it < exploration_iterations:
            num_to_relocate = int(len(particles) * exploration_relocate_ratio)
            if num_to_relocate > 0:
                worst_indices = np.argsort(current_values)[:num_to_relocate]
                new_positions = generate_particles(num_to_relocate, dimensions, bounds)
                particles[worst_indices] = new_positions
                velocities[worst_indices] = np.zeros((num_to_relocate, dimensions))
                p_best[worst_indices] = new_positions
                
                # Recalcula valores para as novas posições
                for idx in worst_indices:
                    dynamic_func = dynamic_function_PSO(func, particles, idx, c3, master_pos, c_master)
                    p_best_values[idx] = dynamic_func(particles[idx])
                    # Atualiza current_values também para a ordenação correta abaixo
                    current_values[idx] = p_best_values[idx]

        # --- RESTRIÇÃO DE RETÂNGULOS (GULOSA) ---
        # Ordena do melhor para o pior (queremos manter os melhores onde estão)
        order = np.argsort(current_values)[::-1]
        accepted_indices: list[int] = []
        accepted_positions: list[np.ndarray] = []

        for idx in order:
            candidate = particles[idx]

            if not accepted_positions:
                accepted_indices.append(idx)
                accepted_positions.append(candidate.copy())
                continue

            max_attempts = 10
            for attempt in range(max_attempts):
                # MUDANÇA 1: Usar check_collision_rect com limites desempacotados
                in_conflict = any(
                    check_collision_rect(acc_pos, candidate, lim_h, lim_v)
                    for acc_pos in accepted_positions
                )

                if not in_conflict:
                    break

                # MUDANÇA 2: Passar a TUPLA side_limits para o resolver
                # Se for a estratégia de borda, passa a função objetivo também
                if conflict_strategy == "push_out_best_edge":
                    resolver(
                        candidate_idx=idx,
                        particles=particles,
                        accepted_positions=np.asarray(accepted_positions),
                        bounds=bounds,
                        side_limits=side_limits,
                        func=func,
                    )
                else:
                    resolver(
                        candidate_idx=idx,
                        particles=particles,
                        accepted_positions=np.asarray(accepted_positions),
                        bounds=bounds,
                        side_limits=side_limits,
                    )
                
                # Atualiza a referência local do candidato após o movimento
                candidate = particles[idx]

            accepted_indices.append(idx)
            accepted_positions.append(candidate.copy())

        # --- PLOTAGEM ---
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
            # Se sua função de plot suportar desenhar as caixas, passe os limites aqui também
            # side_limits=side_limits 
        )

        fig.canvas.draw()
        plt.pause(0.01)

    plt.ioff()
    plt.show()

    # --- PLOT FINAL COM ZOOM E RETÂNGULOS ---
    plot_final_with_rectangles(
        func=func,
        particles=particles,
        side_limits=side_limits,
        master_particle=master_pos,
        margin=50  # margem ao redor dos pontos para o zoom
    )

    return g_best, particles


def plot_final_with_rectangles(
    func,
    particles: np.ndarray,
    side_limits: tuple[float, float],
    master_particle: np.ndarray | None = None,
    margin: float = 50
):
    """
    Plota um mapa final com zoom nos pontos e retângulos de restrição.
    
    :param func: Função objetivo
    :param particles: Posições finais das partículas
    :param side_limits: Tupla (lim_horizontal, lim_vertical) dos retângulos
    :param master_particle: Partícula mestra (opcional)
    :param margin: Margem ao redor dos pontos para definir o zoom
    """
    lim_h, lim_v = side_limits
    scale_factor = 10.0
    
    # Calcula os limites do zoom baseado nas partículas
    x_min = particles[:, 0].min() - margin
    x_max = particles[:, 0].max() + margin
    y_min = particles[:, 1].min() - margin
    y_max = particles[:, 1].max() + margin
    
    # Gera a malha para o contorno
    x = np.linspace(x_min, x_max, 200)
    y = np.linspace(y_min, y_max, 200)
    X, Y = np.meshgrid(x, y)
    Z = func(x=X, y=Y)
    
    # Escala para visualização
    X_plot = X / scale_factor
    Y_plot = Y / scale_factor
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Plota o contorno
    cont = ax.contourf(X_plot, Y_plot, Z, levels=50, cmap='viridis')
    fig.colorbar(cont, ax=ax, label='Valor da função')
    
    # Plota os retângulos de restrição ao redor de cada partícula
    for particle in particles:
        # Centro do retângulo (escalado para visualização)
        cx, cy = particle / scale_factor
        # Dimensões do retângulo (escalado para visualização)
        width = 2 * lim_h / scale_factor
        height = 2 * lim_v / scale_factor
        # Canto inferior esquerdo
        rect_x = cx - lim_h / scale_factor
        rect_y = cy - lim_v / scale_factor
        
        rect = Rectangle(
            (rect_x, rect_y), width, height,
            linewidth=1.5,
            edgecolor='white',
            facecolor='none',
            linestyle='--',
            alpha=0.8
        )
        ax.add_patch(rect)
    
    # Plota as partículas
    particles_scaled = particles / scale_factor
    ax.scatter(
        particles_scaled[:, 0], 
        particles_scaled[:, 1], 
        c='red', s=50, label='Partículas', zorder=5
    )
    
    # Plota a partícula mestra se existir
    if master_particle is not None:
        master_scaled = master_particle / scale_factor
        ax.scatter(
            master_scaled[0], master_scaled[1], 
            c='blue', s=150, marker='*', 
            label='Partícula Mestra', zorder=10
        )
    
    ax.set_xlim(x_min / scale_factor, x_max / scale_factor)
    ax.set_ylim(y_min / scale_factor, y_max / scale_factor)
    ax.set_xlabel('Eixo X')
    ax.set_ylabel('Eixo Y')
    ax.set_title('Posições finais com restrições de retângulos')
    ax.legend(loc='upper right')
    ax.set_aspect('equal', adjustable='box')
    
    plt.tight_layout()
    plt.show()