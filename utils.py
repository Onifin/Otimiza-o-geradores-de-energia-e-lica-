import numpy as np
import matplotlib.pyplot as plt


def plot_3d_surface(
    func: callable,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    num_points: int = 100,
    pontos_avaliados: list[tuple[float, float]] | None = None
):

    x_min, x_max = x_range
    y_min, y_max = y_range

    x = np.linspace(x_min, x_max, num_points)
    y = np.linspace(y_min, y_max, num_points)

    # Malha no domínio real da função (-500 a 500)
    X, Y = np.meshgrid(x, y)
    Z = func(x=X, y=Y)

    # Escala apenas para visualização no gráfico: -500..500 -> -50..50
    X_plot = X / 10.0
    Y_plot = Y / 10.0

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')

    ax.plot_surface(X_plot, Y_plot, Z, cmap='viridis', edgecolor='none', alpha=0.5)

    ax.set_title(label='Função objetivo (PSO)', fontsize=14)
    ax.set_xlabel(xlabel='Eixo X')
    ax.set_ylabel(ylabel='Eixo Y')
    ax.set_zlabel(zlabel='W3(x, y)')

    if pontos_avaliados is not None and len(pontos_avaliados) > 0:
        arr_pontos = np.asarray(pontos_avaliados, dtype=float)

        if arr_pontos.ndim == 1:
            if arr_pontos.size == 2:
                arr_pontos = arr_pontos.reshape(1, 2)
            else:
                print("Pontos avaliados devem ter 2 coordenadas (x, y).")
                arr_pontos = None

        if arr_pontos is not None and arr_pontos.ndim == 2 and arr_pontos.shape[1] == 2:
            Z_pontos = func(x=arr_pontos[:, 0], y=arr_pontos[:, 1])

            # Escala dos pontos também para o sistema visual (-50 a 50)
            arr_pontos_plot = arr_pontos / 10.0
            ax.scatter(
                arr_pontos_plot[:, 0],
                arr_pontos_plot[:, 1],
                Z_pontos,
                color='red',
                s=50,
                label='Pontos avaliados',
            )
            ax.legend()
        else:
            print('Os pontos avaliados devem ter formato (n_pontos, 2) ou (2,)')

    plt.show()


def plot_contour_with_particles(
    func: callable,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    num_points: int,
    pontos_avaliados: np.ndarray,
    ax=None,
    add_colorbar: bool = False,
    iter_num: int | None = None,
    master_particle: np.ndarray | None = None,
):
    """Plota superfície de nível (contorno) e partículas em 2D.

    Se um eixo (`ax`) for passado, o gráfico é atualizado nele; caso
    contrário, um novo `fig, ax` é criado.
    """

    x_min, x_max = x_range
    y_min, y_max = y_range

    x = np.linspace(x_min, x_max, num_points)
    y = np.linspace(y_min, y_max, num_points)

    X, Y = np.meshgrid(x, y)
    Z = func(x=X, y=Y)

    # Escala apenas para visualização no gráfico: -500..500 -> -50..50
    X_plot = X / 10.0
    Y_plot = Y / 10.0

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    else:
        fig = ax.figure
        ax.clear()

    cont = ax.contourf(X_plot, Y_plot, Z, levels=50, cmap='viridis')

    # Só adiciona a barra de cores quando explicitamente pedido
    if add_colorbar:
        fig.colorbar(cont, ax=ax)

    arr_pontos = np.asarray(pontos_avaliados, dtype=float)
    if arr_pontos.ndim == 1 and arr_pontos.size == 2:
        arr_pontos = arr_pontos.reshape(1, 2)

    # Escala dos pontos também para o sistema visual (-50 a 50)
    if arr_pontos.ndim == 2 and arr_pontos.shape[1] == 2:
        arr_pontos_plot = arr_pontos / 10.0
        ax.scatter(arr_pontos_plot[:, 0], arr_pontos_plot[:, 1], c='red', s=30, label='Partículas')
    
    # Plota a partícula mestra em azul
    if master_particle is not None:
        master = np.asarray(master_particle, dtype=float)
        master_plot = master / 10.0
        ax.scatter(master_plot[0], master_plot[1], c='blue', s=100, marker='*', label='Partícula Mestra', zorder=10)
    
    ax.legend(loc='upper right')

    titulo = 'Superfície de nível da função objetivo'
    if iter_num is not None:
        titulo += f' - Iteração {iter_num}'

    ax.set_title(titulo)
    ax.set_xlabel('Eixo X')
    ax.set_ylabel('Eixo Y')

    return fig, ax