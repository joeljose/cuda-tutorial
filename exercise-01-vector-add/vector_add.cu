#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

// Error checking macro — wraps any CUDA API call and exits on failure
#define checkCudaErrors(err) __checkCudaErrors(err, __FILE__, __LINE__)
inline void __checkCudaErrors(cudaError_t err, const char *file, const int line) {
    if (cudaSuccess != err) {
        fprintf(stderr, "CUDA error at %s:%d — %s\n", file, line, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}

// CUDA kernel function - runs on the GPU
// __global__ means this function is called from CPU but executes on GPU
__global__ void vectorAdd(float *a, float *b, float *c, int n) {
    // Calculate the global thread ID
    // Each thread processes one element of the array
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Make sure we don't go beyond the array bounds
    if (index < n) {
        c[index] = a[index] + b[index];
    }
}

int main() {
    // Array size
    int n = 1000000;  // 1 million elements
    size_t bytes = n * sizeof(float);
    
    // Host (CPU) memory allocation
    float *h_a = (float*)malloc(bytes);
    float *h_b = (float*)malloc(bytes);
    float *h_c = (float*)malloc(bytes);
    if (h_a == NULL || h_b == NULL || h_c == NULL) {
        fprintf(stderr, "Failed to allocate host memory!\n");
        exit(EXIT_FAILURE);
    }
    
    // Initialize input arrays on host
    printf("Initializing arrays with %d elements...\n", n);
    for (int i = 0; i < n; i++) {
        h_a[i] = 1.0f;
        h_b[i] = 2.0f;
    }
    
    // Device (GPU) memory allocation
    float *d_a, *d_b, *d_c;
    checkCudaErrors(cudaMalloc(&d_a, bytes));
    checkCudaErrors(cudaMalloc(&d_b, bytes));
    checkCudaErrors(cudaMalloc(&d_c, bytes));

    // Copy data from host to device
    printf("Copying data to GPU...\n");
    checkCudaErrors(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));
    
    // Launch kernel on GPU
    // Using 256 threads per block (common choice)
    int threadsPerBlock = 256;
    int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock;
    
    printf("Launching kernel with %d blocks of %d threads...\n", 
           blocksPerGrid, threadsPerBlock);
    
    // Create CUDA events for timing
    cudaEvent_t start, stop;
    checkCudaErrors(cudaEventCreate(&start));
    checkCudaErrors(cudaEventCreate(&stop));

    checkCudaErrors(cudaEventRecord(start));
    vectorAdd<<<blocksPerGrid, threadsPerBlock>>>(d_a, d_b, d_c, n);
    checkCudaErrors(cudaGetLastError());
    checkCudaErrors(cudaEventRecord(stop));

    // Wait for GPU to finish
    checkCudaErrors(cudaEventSynchronize(stop));
    
    float milliseconds = 0;
    checkCudaErrors(cudaEventElapsedTime(&milliseconds, start, stop));
    
    printf("GPU computation time: %.3f ms\n", milliseconds);
    
    // Copy result back from device to host
    checkCudaErrors(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));
    
    // Verify the result
    printf("Verifying results...\n");
    bool success = true;
    for (int i = 0; i < n; i++) {
        if (h_c[i] != 3.0f) {
            printf("Error at index %d: expected 3.0, got %f\n", i, h_c[i]);
            success = false;
            break;
        }
    }
    
    if (success) {
        printf("SUCCESS! All %d elements computed correctly.\n", n);
        printf("Each element: %.1f + %.1f = %.1f\n", h_a[0], h_b[0], h_c[0]);
    }
    
    // Cleanup
    checkCudaErrors(cudaFree(d_a));
    checkCudaErrors(cudaFree(d_b));
    checkCudaErrors(cudaFree(d_c));
    free(h_a);
    free(h_b);
    free(h_c);

    checkCudaErrors(cudaEventDestroy(start));
    checkCudaErrors(cudaEventDestroy(stop));
    
    return 0;
}
