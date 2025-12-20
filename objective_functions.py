import numpy as np
from numpy import  float64

def rosenbrocks_function(x: float, y: float) -> float:
    x = x/250
    y = y/250
    return 100 * (y - x**2)**2 + (1 - x)**2

def z(x: float, y: float) -> float:
    return -x * np.sin(np.sqrt(np.abs(x))) - y * np.sin(np.sqrt(np.abs(y)))   # pyright: ignore[reportAny]

def w3(x, y):
    return -(z(x, y) - rosenbrocks_function(x, y))

