from math import sqrt, log2

from project.implementations.myDecisionTree import MyDecisionTreeClassifier

import numpy as np

class MyRandomForestClassifier(MyDecisionTreeClassifier):
    def __init__(self,
                 max_features,
                 max_samples,
                 n_estimators,
                 bootstrap,
                 random_state,
                 min_samples_split = 2,
                 max_depth=None,
                 criterion="gini",):
        super().__init__(criterion, max_depth, min_samples_split)
        self._max_features = max_features
        self._max_samples = max_samples
        self._n_estimators = n_estimators
        self._bootstrap = bootstrap
        self._random_state = random_state
        self._zespol = None

    def fit(self, X, y):
        rng = np.random.default_rng(self._random_state)
        liczba_wierszy, liczba_cech = X.shape
        rozmiar_probki = 0

        if self._max_samples <= 1.0:
            rozmiar_probki = int(liczba_wierszy * self._max_samples)
        elif self._max_samples > 1.0:
            rozmiar_probki = int(liczba_wierszy - (liczba_wierszy - self._max_samples))

        zespol = []
        for _ in range(self._n_estimators):
            zespol.append(MyDecisionTreeClassifier(
                self.criterion, self.max_depth, self.min_samples_split
            ))

        probki = []
        for _ in range(self._n_estimators):
            if self._bootstrap:
                idx = rng.choice(np.arange(liczba_wierszy), size=max(1, rozmiar_probki), replace=True)
            else:
                idx = rng.choice(np.arange(liczba_wierszy), size=max(1, rozmiar_probki), replace=False)
            probki.append([X[idx], y[idx]])

        cechy = []
        indeksy_cech = []
        for probka in probki:
            probka_bootstrapowa, etykiety = probka
            m = probka_bootstrapowa.shape[1]
            if self._max_features == "sqrt":
                p = max(1, int(sqrt(m)))
            elif self._max_features == "log2":
                p = max(1, int(log2(m)))
            else:
                p = m
            idx = rng.choice(m, size=p, replace=False)
            cechy.append([probka_bootstrapowa[:, idx], etykiety])
            indeksy_cech.append(idx)

        for drzewo, (cechy_drzewa, etykieta) in zip(zespol, cechy):
            drzewo.fit(cechy_drzewa, etykieta)

        self._zespol = zespol
        self._indeksy_cech = indeksy_cech
        return self

    def predict(self, X):
        glosy = []
        for drzewo, idx in zip(self._zespol, self._indeksy_cech):
            glosy.append(drzewo.predict(X[:, idx]))

        wiekszosc = []
        glosy = np.array(glosy)
        for glos in glosy.T:
            unikalne, licznosci = np.unique(glos, return_counts=True)
            wiekszosc.append(unikalne[np.argmax(licznosci)])

        return np.array(wiekszosc)