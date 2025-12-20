
from utils import plot_3d_surface

from psov3 import restrict_dynamic_PSO
from objective_functions import w3


def func(x, y):
    # Calcula o valor original (que vai de 0 a 4600)
    valor_original = -w3(x, y) + 4000
    
    # Aplica a escala para transformar em 0 a 800 em watts/m²
    valor_corrigido = valor_original * (600 / 4600) + 200

    # Em watts area varrida por gerador 5281 m²
    valor_watts = valor_corrigido*5281

    # Preço da energia 175*1e-6 reais por watts hora 
    # Tempo de operação 20 anos, 365 dias por ano, 24 horas por dia
    valor_reais = valor_watts*360*1e-6*365*20*24  

    return valor_reais

melhor_ponto, particulas = restrict_dynamic_PSO(
    func=func,
    num_particles_start=30,
    num_particles_end=10,
    dimensions=2,
    bounds=(-500, 500),
    iterations=100,
    w_start=0.2,
    w_end=0.2,
    c1=0.7,
    c2=0.5,
    c3_start=0,
    c3_end=0,
    side_limits=(1.64, 16.4),
    exploration_iterations=30,
    exploration_relocate_ratio=0.5,
    master_particle=[500, -500],  # Posição da partícula mestra
    c_master=100000,  # Coeficiente de penalização por distância 
    conflict_strategy="push_out_best_edge"
)

print("Melhor ponto encontrado:", melhor_ponto)
print("Valor da função no melhor ponto:", func(melhor_ponto[0], melhor_ponto[1]))
plot_3d_surface(
    func=func,
    x_range=(-500, 500),
    y_range=(-500, 500),
    num_points=200,
    pontos_avaliados=particulas.tolist()
)
