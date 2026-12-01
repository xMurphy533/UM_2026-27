from sklearn.datasets import load_iris

iris = load_iris()
X = iris.data
y = iris.target

from project.implementations.myDecisionTree import MyDecisionTreeClassifier

drzewo = MyDecisionTreeClassifier(max_depth=3, min_samples_split=2)
drzewo.fit(X, y)
drzewo.wypisz_drzewo()
print("Predykcje:", drzewo.predict(X))