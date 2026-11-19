import numpy as np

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
    pattern_H,
    pattern_H,
    pattern_X,
    pattern_H
]
