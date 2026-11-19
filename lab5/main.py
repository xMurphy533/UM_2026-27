import numpy as np

from lab5.myHopfield import MyHopfieldNetwork
from lab5.wzorce import pattern_H, pattern_X, pattern_T, zaszumioneH
from lab5.wzorce import patterns_2d, more_patterns

N = 25

myHopfield = MyHopfieldNetwork(weights_=None, neurony=N, ilosc_iteracji=10)
myHopfield.fit(patterns_2d)
stan = myHopfield.predict(pattern_H)

print("===== TEST 1 =====")
print("Czy weights_.shape ma wartość (N, N)?")
print(myHopfield.weights_.shape)

print("\n===== TEST 2 ======")
print("Czy weights- jest macierzą symetryczną?")
print(np.allclose(myHopfield.weights_, myHopfield.weights_.T))

print("\n===== TEST 3 ======")
print("Czy diag(weights_) składa się z zer?")
print(np.all(np.diagonal(myHopfield.weights_) == 0))

print("\n===== TEST 4 ======")
print("Czy zapamiętany wzorzec pozostaje stabilny po podaniu go bez szumu?")
print(myHopfield.stabilnosc)

print("\n===== TEST 5 ======")
print("Czy sieć potrafi odtworzyć wzorzec po zmianie kilku bitów?")
myHopfield.predict(zaszumioneH)
print(myHopfield.stabilnosc)

print("\n===== TEST 6 ======")
print("Czy przy asynchronicznej aktualizacji energia ma tendencję do niewzrastania?")
print(myHopfield.historia_energii)