// test_cuda.cu — minimalny test środowiska CUDA
// Sprawdza: (1) czy CUDA wykrywa kartę, (2) czy kernel poprawnie liczy na GPU.
//
// Kompilacja:  nvcc test_cuda.cu -o test_cuda
// Uruchomienie: ./test_cuda

#include <cstdio>
#include <cstdlib>
#include <cmath>

// ---------------------------------------------------------------------------
// Makro do sprawdzania błędów CUDA.
// Owijaj nim KAŻDE wywołanie API CUDA — ciche błędy to godziny straconego
// debugowania. Tę samą zasadę stosuj w całym projekcie.
// ---------------------------------------------------------------------------
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err = (call);                                             \
        if (err != cudaSuccess) {                                             \
            fprintf(stderr, "Blad CUDA w %s:%d -> %s\n",                      \
                    __FILE__, __LINE__, cudaGetErrorString(err));             \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)

// ---------------------------------------------------------------------------
// Kernel: dodawanie wektorów C = A + B.
// Każdy watek liczy dokladnie jeden element wyniku.
// To ten sam wzorzec (1 watek = 1 element), ktorego uzyjesz w naiwnym GEMM.
// ---------------------------------------------------------------------------
__global__ void vectorAdd(const float* A, const float* B, float* C, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // globalny indeks watku
    if (i < n) {                                    // straznik: nie wychodz poza tablice
        C[i] = A[i] + B[i];
    }
}

int main()
{
    // -----------------------------------------------------------------------
    // 1. Informacje o karcie — potwierdza, ze CUDA widzi GPU.
    // -----------------------------------------------------------------------
    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount == 0) {
        fprintf(stderr, "Nie wykryto zadnej karty CUDA.\n");
        return EXIT_FAILURE;
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Wykryto kart(y): %d\n", deviceCount);
    printf("Karta 0: %s\n", prop.name);
    printf("Compute capability: %d.%d\n", prop.major, prop.minor);
    printf("Pamiec globalna: %.2f GB\n",
           prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    printf("Max watkow na blok: %d\n\n", prop.maxThreadsPerBlock);

    // -----------------------------------------------------------------------
    // 2. Przygotowanie danych na CPU (host).
    // -----------------------------------------------------------------------
    const int N = 1 << 20;              // 1 048 576 elementow
    const size_t bytes = N * sizeof(float);

    float* h_A = (float*)malloc(bytes);
    float* h_B = (float*)malloc(bytes);
    float* h_C = (float*)malloc(bytes);

    for (int i = 0; i < N; ++i) {
        h_A[i] = 1.0f;                  // wszedzie 1
        h_B[i] = 2.0f;                  // wszedzie 2  -> wynik powinien byc 3
    }

    // -----------------------------------------------------------------------
    // 3. Alokacja pamieci na GPU (device) i kopia danych host -> device.
    // -----------------------------------------------------------------------
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));

    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

    // -----------------------------------------------------------------------
    // 4. Konfiguracja i uruchomienie kernela.
    //    Liczba blokow zaokraglona w gore, by pokryc wszystkie N elementow.
    // -----------------------------------------------------------------------
    const int threadsPerBlock = 256;
    const int blocks = (N + threadsPerBlock - 1) / threadsPerBlock;

    vectorAdd<<<blocks, threadsPerBlock>>>(d_A, d_B, d_C, N);

    CUDA_CHECK(cudaGetLastError());        // czy uruchomienie kernela sie powiodlo
    CUDA_CHECK(cudaDeviceSynchronize());   // czekaj az kernel skonczy (jest asynchroniczny!)

    // -----------------------------------------------------------------------
    // 5. Kopia wyniku device -> host i weryfikacja poprawnosci.
    // -----------------------------------------------------------------------
    CUDA_CHECK(cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost));

    int errors = 0;
    for (int i = 0; i < N; ++i) {
        if (fabsf(h_C[i] - 3.0f) > 1e-5f) {
            ++errors;
        }
    }

    if (errors == 0) {
        printf("OK: wszystkie %d elementow poprawne (1 + 2 = 3).\n", N);
        printf("Srodowisko CUDA dziala.\n");
    } else {
        printf("BLAD: %d niepoprawnych elementow.\n", errors);
    }

    // -----------------------------------------------------------------------
    // 6. Sprzatanie.
    // -----------------------------------------------------------------------
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    free(h_A);
    free(h_B);
    free(h_C);

    return errors == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
