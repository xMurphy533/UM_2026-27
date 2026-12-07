import numpy as np

class MyHebbClassifier:
    def __init__(self, tempo_uczenia, ilosc_iteracji, skala):
        self.w = None
        self.b = None
        self.eta = tempo_uczenia
        self.ilosc_iteracji = ilosc_iteracji
        self.skala = skala

    def fit(self, X, y):
        ilosc_obserwacji, ilosc_cech = X.shape
        nizsza_klasa = np.min(y)
        y_zmapowane = np.where(y == nizsza_klasa, min(self.skala), max(self.skala))
        self.w = np.zeros(ilosc_cech)
        self.b = 0
        for i in range(self.ilosc_iteracji):
            for x_i, t in zip(X, y_zmapowane):
                self.w = self.w + (self.eta * t * x_i)
                self.b = self.b + (self.eta * t)
        return self

    def decision_function(self, X):
        return X @ self.w + self.b

    def predict(self, X):
        wartosci_decyzyjne = self.decision_function(X)
        predykcje = np.where(wartosci_decyzyjne > 0, max(self.skala), min(self.skala))
        return predykcje