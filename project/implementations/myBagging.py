from project.implementations.myDecisionTree import MyDecisionTreeClassifier
import numpy as np

class MyBaggingClassifier:
    def __init__(self,
                 estimator,
                 n_estimators,
                 max_samples,
                 boostrap,
                 random_state):
        self._estimator = estimator
        self._n_estimators = n_estimators
        self._max_samples = max_samples
        self._boostrap = boostrap
        self._random_state = random_state
        self._zespol = None
        self._probki = None

    def fit(self, X, y):
        rng = np.random.default_rng(self._random_state)
        liczba_wierszy = len(X)
        rozmiar_probki = 0
        if self._max_samples <= 1.0:
            rozmiar_probki = int(liczba_wierszy * self._max_samples)
        elif self._max_samples > 1.0:
            rozmiar_probki = int(liczba_wierszy - (liczba_wierszy - self._max_samples))
        zespol = []
        for n in range(self._n_estimators):
            zespol.append(self._estimator)

        probki = []
        for model in zespol:
            if self._boostrap == True:
                idx = rng.choice(np.arange(liczba_wierszy), size=max(1, rozmiar_probki), replace=True)
                proba_bootstrapowa = X[idx]
                etykiety = y[idx]
                probki.append([proba_bootstrapowa, etykiety])
            else:
                idx = rng.choice(np.arange(liczba_wierszy), size=max(1, rozmiar_probki), replace=False)
                proba_bootstrapowa = X[idx]
                etykiety = y[idx]
                probki.append([proba_bootstrapowa, etykiety])

        for model, (X_proba, y_proba) in zip(zespol, probki):
            model.fit(X_proba, y_proba)

        self._probki = probki
        self._zespol = zespol

    def predict(self, X):
        predykcje = []
        for model in self._zespol:
            predykcje.append(model.predict(X))

        wiekszosc = []
        predykcje = np.array(predykcje)
        for glosy_probki in np.array(predykcje.T):
            unikalne, licznosci = np.unique(glosy_probki, return_counts=True)
            wiekszosc.append(unikalne[np.argmax(licznosci)])

        return np.array((wiekszosc))