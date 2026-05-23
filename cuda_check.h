// cuda_check.h — wspolne makra do sprawdzania bledow CUDA.
// Dolacz przez #include "cuda_check.h" w kazdym pliku .cu projektu.
//
// Zasada: owijaj KAZDE wywolanie API CUDA makrem CUDA_CHECK(...).
// Po kazdym uruchomieniu kernela wywoluj CUDA_CHECK_KERNEL().
// Ciche bledy CUDA to godziny straconego debugowania — zwlaszcza w backpropie.

#ifndef CUDA_CHECK_H
#define CUDA_CHECK_H

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

// ---------------------------------------------------------------------------
// CUDA_CHECK — owija wywolanie API CUDA (cudaMalloc, cudaMemcpy, cudaFree...).
// W razie bledu wypisuje plik, linie i opis, po czym konczy program.
// ---------------------------------------------------------------------------
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err__ = (call);                                           \
        if (err__ != cudaSuccess) {                                           \
            fprintf(stderr, "Blad CUDA w %s:%d -> %s\n",                      \
                    __FILE__, __LINE__, cudaGetErrorString(err__));           \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)

// ---------------------------------------------------------------------------
// CUDA_CHECK_KERNEL — wywoluj OD RAZU po uruchomieniu kernela.
// Lapie dwa rodzaje bledow:
//   1) cudaGetLastError()      — blad samego uruchomienia (zla konfiguracja
//                                 siatki/blokow, za duzo shared memory itp.),
//   2) cudaDeviceSynchronize() — blad wykonania kernela (np. dostep poza zakres).
//
// UWAGA: cudaDeviceSynchronize() czeka na zakonczenie kernela, wiec NIE uzywaj
// tego makra w petli pomiarowej, gdzie zalezy Ci na asynchronicznosci.
// Sluzy do debugowania poprawnosci, nie do benchmarkow.
// ---------------------------------------------------------------------------
#define CUDA_CHECK_KERNEL()                                                   \
    do {                                                                      \
        CUDA_CHECK(cudaGetLastError());                                       \
        CUDA_CHECK(cudaDeviceSynchronize());                                  \
    } while (0)

#endif // CUDA_CHECK_H
