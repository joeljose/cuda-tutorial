#include "vector_ops.h"

// ============================================================================
// Device Functions (run on GPU, called from kernels)
// ============================================================================
// __device__ functions are the GPU equivalent of helper functions.
// They can't be called from the CPU — only from __global__ kernels
// or other __device__ functions.
// ============================================================================

__device__ float deviceMultiply(float a, float b)
{
    return a * b;
}

__device__ float deviceAdd(float a, float b)
{
    return a + b;
}

// ============================================================================
// Kernels (run on GPU, launched from CPU)
// ============================================================================
// Each kernel does one specific operation. In larger projects you might have
// dozens of kernels — keeping them in their own file prevents main.cu from
// becoming unmanageable.
// ============================================================================

__global__ void vectorMultiplyKernel(const float *A, const float *B, float *C, int n)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n)
    {
        C[i] = deviceMultiply(A[i], B[i]);
    }
}

__global__ void vectorAddKernel(const float *A, const float *B, float *C, int n)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n)
    {
        C[i] = deviceAdd(A[i], B[i]);
    }
}

// ============================================================================
// Host Functions (run on CPU, orchestrate GPU work)
// ============================================================================
// Each function has a single responsibility. This makes the code:
//   - Testable: you can test allocation separately from computation
//   - Reusable: same allocate/copy functions work for any operation
//   - Debuggable: errors point to a specific step
// ============================================================================

std::tuple<float *, float *, float *> allocateHostMemory(int numElements)
{
    size_t size = numElements * sizeof(float);

    float *h_A = (float *)malloc(size);
    float *h_B = (float *)malloc(size);
    float *h_C = (float *)malloc(size);

    if (h_A == NULL || h_B == NULL || h_C == NULL)
    {
        fprintf(stderr, "Failed to allocate host memory!\n");
        exit(EXIT_FAILURE);
    }

    // Initialize with random values between 0 and 1
    for (int i = 0; i < numElements; ++i)
    {
        h_A[i] = rand() / (float)RAND_MAX;
        h_B[i] = rand() / (float)RAND_MAX;
    }

    printf("  Allocated %.2f MB on host\n", (3 * size) / 1e6);
    return {h_A, h_B, h_C};
}

std::tuple<float *, float *, float *> allocateDeviceMemory(int numElements)
{
    size_t size = numElements * sizeof(float);

    float *d_A = NULL;
    float *d_B = NULL;
    float *d_C = NULL;

    checkCudaErrors(cudaMalloc(&d_A, size));
    checkCudaErrors(cudaMalloc(&d_B, size));
    checkCudaErrors(cudaMalloc(&d_C, size));

    printf("  Allocated %.2f MB on device\n", (3 * size) / 1e6);
    return {d_A, d_B, d_C};
}

void copyToDevice(float *h_A, float *h_B, float *d_A, float *d_B, int numElements)
{
    size_t size = numElements * sizeof(float);
    checkCudaErrors(cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice));
    printf("  Copied input data to device\n");
}

void copyToHost(float *d_C, float *h_C, int numElements)
{
    size_t size = numElements * sizeof(float);
    checkCudaErrors(cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost));
    printf("  Copied results back to host\n");
}

void launchVectorMultiply(float *d_A, float *d_B, float *d_C, int numElements)
{
    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;

    printf("  Launching multiply kernel: %d blocks x %d threads\n",
           blocksPerGrid, threadsPerBlock);

    vectorMultiplyKernel<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, numElements);
    checkKernelErrors();

    // Wait for kernel to finish before proceeding
    checkCudaErrors(cudaDeviceSynchronize());
}

void launchVectorAdd(float *d_A, float *d_B, float *d_C, int numElements)
{
    int threadsPerBlock = 256;
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;

    printf("  Launching add kernel: %d blocks x %d threads\n",
           blocksPerGrid, threadsPerBlock);

    vectorAddKernel<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, numElements);
    checkKernelErrors();

    checkCudaErrors(cudaDeviceSynchronize());
}

void verifyMultiply(float *h_A, float *h_B, float *h_C, int numElements)
{
    for (int i = 0; i < numElements; ++i)
    {
        float expected = h_A[i] * h_B[i];
        if (fabs(expected - h_C[i]) > 1e-5)
        {
            fprintf(stderr, "  Multiply verification FAILED at element %d! "
                            "Expected %.6f, got %.6f\n", i, expected, h_C[i]);
            exit(EXIT_FAILURE);
        }
    }
    printf("  Multiply verification PASSED\n");
}

void verifyAdd(float *h_A, float *h_B, float *h_C, int numElements)
{
    for (int i = 0; i < numElements; ++i)
    {
        float expected = h_A[i] + h_B[i];
        if (fabs(expected - h_C[i]) > 1e-5)
        {
            fprintf(stderr, "  Add verification FAILED at element %d! "
                            "Expected %.6f, got %.6f\n", i, expected, h_C[i]);
            exit(EXIT_FAILURE);
        }
    }
    printf("  Add verification PASSED\n");
}

void deallocateMemory(float *h_A, float *h_B, float *h_C,
                      float *d_A, float *d_B, float *d_C)
{
    checkCudaErrors(cudaFree(d_A));
    checkCudaErrors(cudaFree(d_B));
    checkCudaErrors(cudaFree(d_C));

    free(h_A);
    free(h_B);
    free(h_C);

    printf("  Freed all memory\n");
}

void cleanUpDevice()
{
    checkCudaErrors(cudaDeviceReset());
    printf("  Device reset complete\n");
}
