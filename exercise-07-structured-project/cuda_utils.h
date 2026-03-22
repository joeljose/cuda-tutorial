#ifndef CUDA_UTILS_H
#define CUDA_UTILS_H

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>

// ============================================================================
// Error Checking Macro
// ============================================================================
// Wraps any CUDA API call and exits with a clear error message on failure.
// Usage: checkCudaErrors(cudaMalloc(&ptr, size));
//
// This is the single most important utility in any CUDA project.
// Without it, CUDA calls fail silently and you get mysterious wrong results.
// ============================================================================
#define checkCudaErrors(err) __checkCudaErrors(err, __FILE__, __LINE__)

inline void __checkCudaErrors(cudaError_t err, const char *file, const int line)
{
    if (cudaSuccess != err)
    {
        fprintf(stderr,
                "CUDA error at %s:%d — %s\n",
                file, line, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}

// ============================================================================
// Kernel Launch Error Check
// ============================================================================
// Kernel launches (<<<>>>) don't return cudaError_t, so we need a separate
// check. Call this immediately after any kernel launch.
// ============================================================================
#define checkKernelErrors()                                          \
    do {                                                             \
        cudaError_t err = cudaGetLastError();                        \
        if (cudaSuccess != err) {                                    \
            fprintf(stderr, "Kernel launch error at %s:%d — %s\n",  \
                    __FILE__, __LINE__, cudaGetErrorString(err));     \
            exit(EXIT_FAILURE);                                      \
        }                                                            \
    } while (0)

// ============================================================================
// GPU Info
// ============================================================================
// Print basic GPU information — useful for debugging and knowing what
// hardware you're running on.
// ============================================================================
inline void printGPUInfo()
{
    int deviceCount = 0;
    checkCudaErrors(cudaGetDeviceCount(&deviceCount));

    if (deviceCount == 0) {
        fprintf(stderr, "No CUDA-capable GPU detected!\n");
        exit(EXIT_FAILURE);
    }

    cudaDeviceProp prop;
    checkCudaErrors(cudaGetDeviceProperties(&prop, 0));

    printf("GPU: %s\n", prop.name);
    printf("  Compute capability: %d.%d\n", prop.major, prop.minor);
    printf("  SMs: %d\n", prop.multiProcessorCount);
    printf("  Max threads/block: %d\n", prop.maxThreadsPerBlock);
    printf("  Global memory: %.0f MB\n", prop.totalGlobalMem / 1e6);
    printf("  Shared memory/block: %.0f KB\n", prop.sharedMemPerBlock / 1024.0);
}

#endif // CUDA_UTILS_H
