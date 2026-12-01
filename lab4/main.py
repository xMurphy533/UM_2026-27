import numpy as np
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler

from project.implementations.myHebb import MyHebbClassifier

X_BRAMKI = np.array([
    [-1, -1],
    [-1, 1],
    [1, -1],
    [1, 1]
])

y_AND = np.array(
    [-1, -1, -1, 1]
)

y_OR = np.array(
    [-1, 1, 1, 1]
)

y_XOR = np.array(
    [-1, 1, 1, -1]
)

iris = load_iris()
mask = iris.target < 2
X_IRIS = iris.data[mask][:, [2, 3]]
y_IRIS = iris.target[mask]
y_IRIS = np.where(y_IRIS == 0, -1, 1)
scaler = StandardScaler()
X_iris_scaled = (
    scaler.fit_transform(
        X_IRIS
    )
)

myhebb_AND = MyHebbClassifier(1.0, 1)
myhebb_AND.fit(X_BRAMKI, y_AND)
print(f"Wektor wag {myhebb_AND.w} i bias {myhebb_AND.b} dla bramki logicznej AND")

myhebb_OR = MyHebbClassifier(1.0, 1)
myhebb_OR.fit(X_BRAMKI, y_OR)
print(f"Wektor wag {myhebb_OR.w} i bias {myhebb_OR.b} dla bramki logicznej OR")

myhebb_XOR = MyHebbClassifier(1.0, 1)
myhebb_XOR.fit(X_BRAMKI, y_XOR)
print(f"Wektor wag {myhebb_XOR.w} i bias {myhebb_XOR.b} dla bramki logicznej XOR")

myhebb_IRIS = MyHebbClassifier(1.0, 1)
myhebb_IRIS.fit(X_iris_scaled, y_IRIS)
print(f"Wektor wag {myhebb_IRIS.w} i bias {myhebb_IRIS.b} dla dwóch klas zbioru Iris")
