import numpy as np

from estructuras2d import periodicidad
from estructuras2d.periodicidad import envolver, imagen_minima


def test_envolver_deja_todo_dentro_de_la_caja():
    caja = np.array([10.0, 5.0])     # caja de simulación: [0, 10) x [0, 5)
    pos = np.array([[-0.5, 6.0],        # se sale por la izquierda y por arriba
                    [10.0, 5.0],        # justo en el borde L (caso del redondeo)
                    [23.2, -11.0]])     # varias vueltas, en posición positiva y negativa
    p = envolver(pos, caja)
    assert np.all(p >= 0) and np.all(p < caja)  # todo dentro de la caja [0, Lx) x [0, Ly)

    # comprobación de los valores esperados calculados a mano
    assert np.allclose(p, [[9.5, 1.0],
                           [0.0, 0.0],      # allclose en vez de == por el redondeo
                           [3.2, 4.0]])


def test_imagen_minima_coincide_con_las_nueve_copias():
    """La imagen mínima debe dar la misma distancia que probar a mano la caja original
       y sus 8 copias vecinas y quedarse con la menor."""
    rng = np.random.default_rng(1)  # semilla fija para reproducibilidad
    caja = np.array([7.0, 4.0])
    a = rng.uniform(0, 1, (500, 2)) * caja      # 500 partículas aleatorias dentro de la caja
    b = rng.uniform(0, 1, (500, 2)) * caja      # otras 500 --> son 500 parejas (a, b)

    # distancia que da la función
    d = imagen_minima(b - a, caja)
    distancia_funcion = np.linalg.norm(d, axis=1)

    # distancia a mano: se prueban la caja original y sus 8 copias vecinas y se toma la menor
    distancia_a_mano = np.full(500, np.inf)     # empieza en infinito
    for sx in (-1, 0, 1):
        for sy in (-1, 0, 1):
            copia = np.array([sx, sy]) * caja               # desplazamiento de la copia, p. ej. (7, 0)
            dist = np.linalg.norm(b + copia - a, axis=1)    # de a a esa copia de b
            distancia_a_mano = np.minimum(distancia_a_mano, dist)   # se queda con la menor

    # las dos distancias deben coincidir
    assert np.allclose(distancia_funcion, distancia_a_mano)


def test_solo_usa_xp(monkeypatch):
    # sin np en el módulo ni en los valores por defecto: si una función no usa o no pasa xp, falla
    caja = np.array([10.0, 5.0])
    pos = np.array([[-0.5, 6.0], [10.0, 5.0]])
    esperado = envolver(pos, caja)
    minima = imagen_minima(pos, caja)
    monkeypatch.setattr(periodicidad, "np", None)
    for funcion in (envolver, imagen_minima):
        monkeypatch.setattr(funcion, "__defaults__", funcion.__defaults__[:-1] + (None,))     # xp es el último
    np.testing.assert_array_equal(envolver(pos, caja, xp=np), esperado)
    np.testing.assert_array_equal(imagen_minima(pos, caja, xp=np), minima)
