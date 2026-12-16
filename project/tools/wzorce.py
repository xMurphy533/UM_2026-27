import numpy as np
import random

pattern_T = np.array([
    [ 1,  1,  1,  1,  1],
    [-1, -1,  1, -1, -1],
    [-1, -1,  1, -1, -1],
    [-1, -1,  1, -1, -1],
    [-1, -1,  1, -1, -1]
])

pattern_X = np.array([
    [ 1, -1, -1, -1,  1],
    [-1,  1, -1,  1, -1],
    [-1, -1,  1, -1, -1],
    [-1,  1, -1,  1, -1],
    [ 1, -1, -1, -1,  1]
])

pattern_H = np.array([
    [ 1, -1, -1, -1,  1],
    [ 1, -1, -1, -1,  1],
    [ 1,  1,  1,  1,  1],
    [ 1, -1, -1, -1,  1],
    [ 1, -1, -1, -1,  1]
])

zaszumioneH = np.array([
    [ -1, 1, -1, -1,  1],
    [ -1, 1, -1, -1,  1],
    [ 1,  1,  1,  1,  1],
    [ 1, -1, -1, -1,  -1],
    [ 1, -1, -1, -1,  1]
])

patterns_2d = [
    pattern_H,
    pattern_X,
    pattern_H
]

more_patterns = [
    pattern_H,
    pattern_X,
    pattern_T,
    pattern_T,
    pattern_X,
    pattern_H
]

def dodajSzum(obraz, poziom_szumu, seed, N):
    zaszumiony_obraz = obraz.copy().flatten()
    liczba_pikseli = len(zaszumiony_obraz)

    ile_zmienic = int(liczba_pikseli * (poziom_szumu / 100.0))
    rng = random.Random(seed)
    indeksy_do_zepsucia = rng.sample(range(liczba_pikseli), ile_zmienic)

    for i in indeksy_do_zepsucia:
        zaszumiony_obraz[i] *= -1

    return zaszumiony_obraz.reshape((N, N))
