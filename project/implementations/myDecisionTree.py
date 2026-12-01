import numpy as np

class Wezel:
    def __init__(self, rodzic=None, dziecko_lewe=None, dziecko_prawe=None, cecha=None, prog=None, gini=None, wartosc=None):
        self.rodzic = rodzic
        self.dziecko_lewe = dziecko_lewe
        self.dziecko_prawe = dziecko_prawe
        self.cecha = cecha
        self.prog = prog
        self.gini = gini
        self.wartosc = wartosc

class MyDecisionTreeClassifier:
    def __init__(self, criterion="gini", max_depth=None, min_samples_split=2):
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.korzen = None

    def policz_udzialy(self, klasy):
        _, liczebnosci = np.unique(klasy, return_counts=True)
        udzialy = (liczebnosci / len(klasy))
        return udzialy

    def gini(self, p): # K - klasy, p - udzialy
        return 1.0 - np.sum(p ** 2)

    def najlepszy_podzial(self, X, y):
        n_probek, n_cech = X.shape
        g_parent = self.gini(self.policz_udzialy(y))
        najlepsze_delta_g = 0.0
        najlepsza_cecha = None
        najlepszy_prog = None
        for cecha in range(n_cech):
            kolumna = X[:, cecha]
            unikalne_posortowane = np.unique(kolumna)
            if len(unikalne_posortowane) < 2:
                continue
            progi = []
            for i in range (len(unikalne_posortowane) - 1):
                srodek = (unikalne_posortowane[i] + unikalne_posortowane[i + 1]) / 2
                progi.append(srodek)
            for prog in progi:
                lewo = kolumna <= prog
                y_lewo = y[lewo]
                y_prawo = y[~lewo]
                if len(y_lewo) == 0 or len(y_prawo) == 0:
                    continue
                gini_lewo = self.gini(self.policz_udzialy(y_lewo))
                gini_prawo = self.gini(self.policz_udzialy(y_prawo))
                waga_lewo = len(y_lewo) / n_probek
                waga_prawo = len(y_prawo) / n_probek
                g_split = (waga_lewo * gini_lewo) + (waga_prawo * gini_prawo)
                delta_g = g_parent - g_split
                if delta_g > najlepsze_delta_g:
                    najlepsze_delta_g = delta_g
                    najlepsza_cecha = cecha
                    najlepszy_prog = prog
        return najlepsze_delta_g, najlepsza_cecha, najlepszy_prog

    def utworz_lisc(self, y, g_parent, rodzic):
        wartosci, liczebnosci = np.unique(y, return_counts=True)
        najczestsza_klasa = wartosci[np.argmax(liczebnosci)]
        return Wezel(rodzic=rodzic, gini=g_parent, wartosc=najczestsza_klasa)

    def buduj_drzewo(self, X, y, glebokosc=0, rodzic=None):
        g_parent = self.gini(self.policz_udzialy(y))
        najlepsze_delta_g, najlepsza_cecha, najlepszy_prog = self.najlepszy_podzial(X, y)

        czysty_wezel = len(np.unique(y)) == 1
        glebokosc = (self.max_depth is not None) and (glebokosc >= self.max_depth)
        probki = len(y) < self.min_samples_split
        brak_poprawy = (najlepsza_cecha is None) or (najlepsze_delta_g <= 0)

        if czysty_wezel or glebokosc or probki or brak_poprawy:
            return self.utworz_lisc(y, g_parent, rodzic)

        lewo = X[:, najlepsza_cecha] <= najlepszy_prog

        wezel = Wezel(
            rodzic=rodzic,
            cecha=najlepsza_cecha,
            prog=najlepszy_prog,
            gini=g_parent
        )
        wezel.dziecko_lewe = self.buduj_drzewo(
            X[lewo], y[lewo], glebokosc = glebokosc + 1, rodzic=wezel
        )
        wezel.dziecko_prawe = self.buduj_drzewo(
            X[~lewo], y[~lewo], glebokosc = glebokosc + 1, rodzic = wezel
        )
        return wezel

    def predykcja_probki(selfself, x, wezel):
        while wezel.wartosc is None:
            if x[wezel.cecha] <= wezel.prog:
                wezel = wezel.dziecko_lewe
            else:
                wezel = wezel.dziecko_prawe
        return wezel.wartosc

    def fit(self, X, y):
        delta, cecha, prog = self.najlepszy_podzial(X, y)
        self.korzen = self.buduj_drzewo(X, y, glebokosc=0, rodzic=None)
        return self

    def predict(self, X):
        if self.korzen is None:
            print("Model nie został jeszcze dopasowany (wywołaj fit()).")
            return
        wyniki = [self.predykcja_probki(x, self.korzen) for x in X]
        return np.array(wyniki)

    def wypisz_drzewo(self, wezel=None, glebokosc=0, etykieta="korzen"):
        if self.korzen is None:
            print("Drzewo jest puste (wywołaj najpierw fit).")
            return

        if wezel is None:
            wezel = self.korzen

        wciecie = "  " * glebokosc
        if wezel.wartosc is not None:
            print(f"{wciecie}[{etykieta}] Liść -> klasa = {wezel.wartosc} (gini = {wezel.gini:.3f})")
            return

        print(
            f"{wciecie}[{etykieta}] cecha_{wezel.cecha} <= {wezel.prog:.4f} "
            f"(gini = {wezel.gini:.3f})"
        )
        self.wypisz_drzewo(wezel.dziecko_lewe, glebokosc + 1, etykieta="TAK (<=)")
        self.wypisz_drzewo(wezel.dziecko_prawe, glebokosc + 1, etykieta="NIE (>)")