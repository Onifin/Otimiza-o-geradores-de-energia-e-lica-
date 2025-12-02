# import numpy as np
# import matplotlib.pyplot as plt

# def z(x, y):
#     return -x * np.sin(np.sqrt(np.abs(x))) - y * np.sin(np.sqrt(np.abs(y)))

# def r(x, y):
#     return 100 * (y - x**2)**2 + (1 - x)**2

# def w3(x, y):
#     return -(z(x, y) - r(x, y))

# grid_bounds = (-500, 500)

# x = np.linspace(grid_bounds[0], grid_bounds[1], 400)
# y = np.linspace(grid_bounds[0], grid_bounds[1], 400)
# X, Y = np.meshgrid(x, y)
# X = X/250
# Y = Y/250

# Z = w3(X, Y)


# fig = plt.figure(figsize=(10, 7))
# ax = fig.add_subplot(111, projection='3d')
# ax.plot_surface(X, Y, Z, cmap='viridis', edgecolor='none')
# ax.set_title('3D Surface Plot of w3(x, y)')
# ax.set_xlabel('X axis')
# ax.set_ylabel('Y axis')
# ax.set_zlabel('w3(x, y)')
# plt.show()


import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm

from pso import rastrigin, generate_particles, calculate_speed

# Geração de partículas iniciais para demonstração
particulas = generate_particles(10, 2, (-5.12, 5.12))

# # 1. Configuração do Espaço de Busca
# # O padrão é geralmente entre -5.12 e 5.12
# x = np.linspace(-5.12, 5.12, 100)
# y = np.linspace(-5.12, 5.12, 100)

# # Cria uma malha (grid) combinando todos os pontos de X com Y
# X, Y = np.meshgrid(x, y)

# # 2. Calcula a "Altura" (Z) para cada ponto
# Z = rastrigin(X, Y)

# # 3. Plotagem 3D
# fig = plt.figure(figsize=(10, 7))
# ax = fig.add_subplot(111, projection='3d')

# # Cria a superfície
# surf = ax.plot_surface(X, Y, Z, cmap=cm.viridis, edgecolor='none', alpha=0.5)

# # Detalhes visuais
# ax.set_title('Função de Rastrigin (Desafio para PSO)', fontsize=14)
# ax.set_xlabel('Eixo X')
# ax.set_ylabel('Eixo Y')
# ax.set_zlabel('Custo (Fitness)')

# # Adiciona uma barra de cores para indicar a profundidade
# fig.colorbar(surf, shrink=0.5, aspect=5)


# # Marca o Ótimo Global (0,0) com um ponto vermelho
# ax.scatter(0, 0, 0, color='red', s=50, label='Ótimo Global (0,0)')

# # Plota as partículas geradas
# part_x = particulas[:, 0]
# part_y = particulas[:, 1]
# part_z = rastrigin(part_x, part_y)
# ax.scatter(part_x, part_y, part_z, color='blue', s=100, label='Partículas', alpha=1)

# ax.legend()

plt.show()