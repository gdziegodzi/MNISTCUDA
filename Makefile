# ============================================================================
#  Makefile — projekt MLP na MNIST w CUDA
#  Karta docelowa: GTX 1650 Ti (Turing, compute capability 7.5)
# ============================================================================

# --- Kompilator i flagi ----------------------------------------------------
NVCC      := nvcc
ARCH      := -arch=sm_75
# -O2        : optymalizacja kodu hosta i device
# -std=c++17 : nowoczesny standard C++ dla kodu hosta
# -lineinfo  : informacje o liniach zrodlowych (przydatne przy debugowaniu/profilowaniu)
NVCCFLAGS := $(ARCH) -O2 -std=c++17 -lineinfo

# Flagi do budowania wersji debug (cel `make debug`):
#   -g  : symbole debugowe kodu hosta
#   -G  : symbole debugowe kodu device (kerneli) — WYLACZA optymalizacje GPU
DEBUGFLAGS := $(ARCH) -g -G -std=c++17

# --- Pliki -----------------------------------------------------------------
# Na razie tylko test srodowiska. W miare rozwoju projektu dopisuj tu kolejne
# pliki, np.:  SRCS := main.cu mnist_loader.cu network.cu kernels/matmul.cu ...
SRCS   := test_cuda.cu
TARGET := test_cuda

# --- Wykrywanie systemu (Windows vs Linux/WSL) -----------------------------
# Na Windowsie plik wynikowy ma rozszerzenie .exe, a do czyszczenia uzywamy
# innej komendy niz na Linuksie.
ifeq ($(OS),Windows_NT)
    EXE    := $(TARGET).exe
    # usuwa plik wynikowy oraz produkty uboczne kompilacji nvcc na Windowsie
    RM_CMD := del /Q $(TARGET).exe $(TARGET).lib $(TARGET).exp 2>nul
else
    EXE    := $(TARGET)
    RM_CMD := rm -f $(TARGET)
endif

# ============================================================================
#  Cele (targets)
# ============================================================================

# Cel domyslny — budowanie wersji zoptymalizowanej.
.PHONY: all
all: $(EXE)

# Reguła budowania pliku wykonywalnego.
$(EXE): $(SRCS)
	$(NVCC) $(NVCCFLAGS) $(SRCS) -o $(TARGET)

# Budowanie wersji debug (z symbolami device, do cuda-gdb / Nsight).
.PHONY: debug
debug: $(SRCS)
	$(NVCC) $(DEBUGFLAGS) $(SRCS) -o $(TARGET)

# Zbuduj i od razu uruchom.
.PHONY: run
run: $(EXE)
	.\$(EXE)

# Usuniecie produktow kompilacji.
.PHONY: clean
clean:
	$(RM_CMD)

# Krotka pomoc.
.PHONY: help
help:
	@echo Dostepne cele:
	@echo   make        - zbuduj wersje zoptymalizowana
	@echo   make debug  - zbuduj wersje debug (-g -G, do cuda-gdb/Nsight)
	@echo   make run    - zbuduj i uruchom
	@echo   make clean  - usun produkty kompilacji
