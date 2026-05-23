# Checklista projektu — MLP na MNIST w CUDA

Plan realizacji: 3 tygodnie + faza przygotowawcza, ~20h/tydzień.
Kamienie milowe oznaczone 🎯 — zamykają fazę dopiero gdy są odhaczone.

**Zasada przewodnia: najpierw DZIAŁA, potem SZYBKO.**
Nie optymalizuj GEMM, dopóki backprop nie liczy poprawnych gradientów — inaczej
nie odróżnisz wolnego kodu od błędnego.

---

## Faza 0 — Konfiguracja + nauka CUDA (dni 1–4)

### Środowisko
- [x] Zainstalowany sterownik NVIDIA, działa `nvidia-smi`
- [x] Zainstalowany CUDA Toolkit, działa `nvcc --version`
- [x] Skompilowany i uruchomiony przykład (dodawanie wektorów)
- [x] Repozytorium git założone
- [ ] Makefile / CMake budujący projekt jednym poleceniem
- [ ] Makro `CUDA_CHECK` owija każde wywołanie API CUDA
- [ ] Pobrane 4 pliki MNIST w formacie IDX

### Nauka CUDA (nie przeskakuj!)
- [ ] Rozumiem hierarchię wątek → blok → siatka
- [ ] Umiem indeksować dane przez `blockIdx` / `threadIdx` / `blockDim`
- [ ] Rozumiem różnicę global vs shared memory
- [ ] Wiem, że kernele są asynchroniczne (`cudaDeviceSynchronize`)
- [ ] Napisany ćwiczebny kernel: dodawanie wektorów
- [ ] Napisany naiwny GEMM (1 wątek = 1 element), przetestowany na 4×4
- 🎯 [ ] Naiwny GEMM daje poprawny wynik na ręcznie policzonej macierzy

---

## Tydzień 1 — Dane + forward pass (dni 5–11)

### Wczytywanie danych
- [ ] Parser plików IDX (uwaga: big-endian, `__builtin_bswap32`)
- [ ] Dane wczytane i znormalizowane do [0,1]
- [ ] Kilka obrazów zapisanych do PGM — wyglądają jak cyfry
- [ ] Dane skopiowane do pamięci GPU (raz, na stałe)

### Kernele forward
- [ ] ReLU forward (element-wise)
- [ ] Bias add (broadcast wektora na wiersze)
- [ ] Softmax + cross-entropy (z odejmowaniem maksimum!)
- [ ] Inicjalizacja wag metodą He (σ = √(2/n_in))

### Sklejenie
- [ ] Forward pass całej sieci 784 → 128 → 10
- [ ] Wyjście softmaxa sumuje się do 1 (sprawdzone)
- 🎯 [ ] Sieć z losowymi wagami wypisuje sensowną wartość loss

---

## Tydzień 2 — Backprop + trening (dni 12–18)

### Weryfikacja na małej sieci (zrób to PRZED pełnym treningiem)
- [ ] Ręcznie policzone gradienty dla sieci 2-2-2
- [ ] Backprop w kodzie zgadza się z ręcznym wynikiem

### Kernele backward
- [ ] `dZ2 = (P - Y) / B`
- [ ] `dW2 = A1ᵀ · dZ2`
- [ ] `db2 = suma dZ2 po batchu`
- [ ] `dA1 = dZ2 · W2ᵀ`
- [ ] `dZ1 = dA1 ⊙ (Z1 > 0)`   ← backward ReLU
- [ ] `dW1 = Xᵀ · dZ1`
- [ ] `db1 = suma dZ1 po batchu`
- [ ] Kernel SGD: `W ← W − η·dW`

### Pętla treningowa
- [ ] Tasowanie indeksów co epokę
- [ ] Iteracja po mini-batchach (B=64)
- [ ] Liczenie accuracy na zbiorze testowym
- [ ] Pierwszy trening odpalony (loss NIE jest NaN)
- [ ] Loss spada, accuracy rośnie z epoki na epokę
- 🎯 [ ] Sieć osiąga ~95% accuracy na zbiorze testowym

---

## Tydzień 3 — Optymalizacja + pomiary + raport (dni 19–25)

### Tiled GEMM
- [ ] Kernel GEMM z shared memory (kafle 16×16)
- [ ] Daje IDENTYCZNY wynik co naiwny (sprawdzone)
- [ ] Zmierzone przyspieszenie tiled vs naiwny

### Porównanie CPU
- [ ] Sekwencyjna wersja CPU tych samych operacji
- [ ] Wyniki CPU i GPU zgodne (do błędu zaokrągleń)

### Pomiary
- [ ] Pomiar `cudaEvent`: czas epoki CPU / GPU naiwny / GPU tiled
- [ ] Czasy pojedynczych kerneli
- [ ] Krzywa loss + accuracy do CSV → wykres
- [ ] Macierz pomyłek do CSV

### Sprawozdanie
- [ ] Wklejone sekcje: opis problemu, analiza, algorytmy
- [ ] Sekcja środowisko testowe (model karty, CUDA, CPU)
- [ ] Wykresy: przyspieszenie, krzywa uczenia, macierz pomyłek
- [ ] Wnioski
- 🎯 [ ] Projekt + sprawozdanie kompletne

---

## Bufor (dni 26–27)

- [ ] Zapas na poślizg — NIE planuj tu nic
- [ ] Ostatni przegląd kodu i sprawozdania przed oddaniem

---

## Dwie rzeczy, które najłatwiej pominąć, a najbardziej bolą

1. **Makro `CUDA_CHECK` od pierwszego dnia** — ciche błędy CUDA to godziny
   straconego debugowania.
2. **Weryfikacja backpropu na sieci 2-2-2 przed pełnym treningiem** — odróżnia
   błąd w gradiencie od błędu gdzie indziej.
