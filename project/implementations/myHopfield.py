import numpy as np

class MyHopfieldNetwork:
    def __init__(self, weights_, neurony, ilosc_iteracji):
        self.weights_ = weights_
        self.neurony = neurony
        self.energia = None
        self.ilosc_iteracji = ilosc_iteracji
        self.stabilnosc = None
        self.historia_stanow = None
        self.historia_energii = None

    #patterns = [literaX, literaH]
    def fit(self, patterns):
        iloczyn_zewnetrzny = []
        for wzorzec in patterns:
            iloczyn_zewnetrzny.append(np.outer(wzorzec, wzorzec))
        macierz_wag = (1/self.neurony) * np.sum(iloczyn_zewnetrzny, axis=0)
        np.fill_diagonal(macierz_wag, 0)
        self.weights_ = macierz_wag

    def predict(self, state):
        n = 0
        state = np.asarray(state).flatten().copy()
        historia_stanow = [state.copy()]
        historia_energii = [self.energy(state)]
        osiagnieto_stabilnosc = False

        for n in range(1, self.ilosc_iteracji + 1):
            poprzedni_stan = state.copy()
            for i in range(self.weights_.shape[0]):
                pobudzenie = np.dot(self.weights_[i], state)
                if pobudzenie > 0:
                    state[i] = 1
                elif pobudzenie < 0:
                    state[i] = -1
            historia_stanow.append(state.copy())
            historia_energii.append(self.energy(state))
            if np.array_equal(state, poprzedni_stan):
                osiagnieto_stabilnosc = True
                break
        self.stabilnosc = osiagnieto_stabilnosc
        self.historia_stanow = historia_stanow
        self.historia_energii = historia_energii
        return state


    def energy(self, state):
        state = np.asarray(state).flatten().copy()
        energia = -0.5 * float(state.T @ self.weights_ @ state)
        self.energia = energia
        return energia
