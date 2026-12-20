## Dane i problem
Pima Indians Diabetes — zadanie klasyfikacji binarnej (prognozowanie wystąpienia cukrzycy na podstawie parametrów medycznych pacjentek, takich jak:
- poziom glukozy, BMI;
- ciśnienie krwi;
- insulina;
- wiek.
- 
Wszystkie cechy są liczbowe, ale mają zupełnie różne skale, są ze sobą skorelowane oraz zawierają ukryte braki zakodowane jako zera, a klasy nie są idealnie zbalansowane.

## Wybrane metody
- **PCA** - pasuje jako etap analizy i redukcji wymiaru, ponieważ cechy medyczne są skorelowane i wyrażone w różnych jednostkach. Pozwala ograniczyć redundancję informacji i sprawdzić, ile wariancji danych da się wyjaśnić w mniejszej liczbie składowych.
- **Bagging drzew decyzyjnych** - dobrze pasuje do danych medycznych z nieliniowymi zależnościami i szumem. Pojedyncze drzewo na tak niewielkim zbiorze jest bardzo wrażliwe na drobne zmiany w danych treningowych, a uśrednianie zespołu drzew stabilizuje wynik.

## Dlaczego taki wybór?
- **PCA** to metoda **nienadzorowana** i **liniowa** — nie patrzy na etykietę (czy pacjentka ma cukrzycę), tylko szuka ortogonalnych kierunków maksymalizujących wariancję samych cech.
- **Bagging drzew decyzyjnych** to metoda **nadzorowana** i **nieliniowa** (zespołowa) — wykorzystuje etykiety klas, losuje ze zwracaniem próbki bootstrapowe, buduje na nich wiele niezależnych drzew decyzyjnych i podejmuje ostateczną decyzję przez głosowanie większościowe.

## Minusy wyboru
- **PCA** jest wrażliwe na skalę cech (wymaga wcześniejszej standaryzacji) i na wartości odstające, gubi nieliniowe zależności oraz utrudnia interpretację medyczną. Dodatkowo kierunek największej wariancji nie musi być kierunkiem najlepiej rozdzielającym chorych od zdrowych.
- **Bagging** zmniejsza wariancję, ale nie eliminuje obciążenia (bias) słabych modeli bazowych, a przy dużej liczbie drzew traci prostą interpretowalność pojedynczego drzewa. Jeśli w danych zostaną niepoprawne zera, Bagging nadal nauczy się na zaszumionych danych.

## Dlaczego inne metody mogą być mniej odpowiednie?
- Jedno drzewo decyzyjne jest bardzo łatwe do interpretacji, ale na małym zbiorze zaszumionych danych ma wysoką wariancję i łatwo się przeucza.
- Liniowy SVM zakładają liniową separowalność klas, która w danych medycznych często nie występuje, a dodatkowo są wrażliwe na brak skalowania i wartości odstające.
- Reguła Hebba nie radzi sobie dobrze ze współliniowością cech i nieliniowymi granicami decyzyjnymi.
