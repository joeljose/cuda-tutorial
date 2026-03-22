#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <cuda_runtime.h>

// Error checking macro
#define checkCudaErrors(err) __checkCudaErrors(err, __FILE__, __LINE__)
inline void __checkCudaErrors(cudaError_t err, const char *file, const int line) {
    if (cudaSuccess != err) {
        fprintf(stderr, "CUDA error at %s:%d — %s\n", file, line, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}

// CUDA kernel for vector addition
__global__ void vectorAddGPU(float *a, float *b, float *c, int n) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        c[index] = a[index] + b[index];
    }
}

// CPU function for vector addition
void vectorAddCPU(float *a, float *b, float *c, int n) {
    for (int i = 0; i < n; i++) {
        c[i] = a[i] + b[i];
    }
}

int main() {
    // Array size - try different sizes!
    int n = 10000000;  // 10 million elements
    size_t bytes = n * sizeof(float);
    
    printf("Vector Addition Performance Comparison\n");
    printf("=====================================\n");
    printf("Array size: %d elements (%.2f MB)\n\n", n, bytes / 1e6);
    
    // Allocate host memory
    float *h_a = (float*)malloc(bytes);
    float *h_b = (float*)malloc(bytes);
    float *h_c_cpu = (float*)malloc(bytes);
    float *h_c_gpu = (float*)malloc(bytes);
    if (h_a == NULL || h_b == NULL || h_c_cpu == NULL || h_c_gpu == NULL) {
        fprintf(stderr, "Failed to allocate host memory!\n");
        exit(EXIT_FAILURE);
    }
    
    // Initialize arrays
    printf("Initializing arrays...\n");
    for (int i = 0; i < n; i++) {
        h_a[i] = (float)i;
        h_b[i] = (float)(i * 2);
    }
    
    // ==================== CPU COMPUTATION ====================
    printf("\n--- CPU Computation ---\n");
    clock_t cpu_start = clock();
    
    vectorAddCPU(h_a, h_b, h_c_cpu, n);
    
    clock_t cpu_end = clock();
    double cpu_time = ((double)(cpu_end - cpu_start)) / CLOCKS_PER_SEC * 1000.0;
    printf("CPU Time: %.3f ms\n", cpu_time);
    
    // ==================== GPU COMPUTATION ====================
    printf("\n--- GPU Computation ---\n");
    
    // Allocate device memory
    float *d_a, *d_b, *d_c;
    checkCudaErrors(cudaMalloc(&d_a, bytes));
    checkCudaErrors(cudaMalloc(&d_b, bytes));
    checkCudaErrors(cudaMalloc(&d_c, bytes));

    // Create CUDA events for timing
    cudaEvent_t start, stop;
    checkCudaErrors(cudaEventCreate(&start));
    checkCudaErrors(cudaEventCreate(&stop));

    // Start timing (including memory transfers)
    checkCudaErrors(cudaEventRecord(start));

    // Copy to device
    checkCudaErrors(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));
    
    // Launch kernel
    int threadsPerBlock = 256;
    int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock;
    vectorAddGPU<<<blocksPerGrid, threadsPerBlock>>>(d_a, d_b, d_c, n);
    checkCudaErrors(cudaGetLastError());

    // Copy result back
    checkCudaErrors(cudaMemcpy(h_c_gpu, d_c, bytes, cudaMemcpyDeviceToHost));

    checkCudaErrors(cudaEventRecord(stop));
    checkCudaErrors(cudaEventSynchronize(stop));

    float gpu_time_total = 0;
    checkCudaErrors(cudaEventElapsedTime(&gpu_time_total, start, stop));
    printf("GPU Time (including transfers): %.3f ms\n", gpu_time_total);
    
    // Now time just the kernel execution
    checkCudaErrors(cudaEventRecord(start));
    vectorAddGPU<<<blocksPerGrid, threadsPerBlock>>>(d_a, d_b, d_c, n);
    checkCudaErrors(cudaGetLastError());
    checkCudaErrors(cudaEventRecord(stop));
    checkCudaErrors(cudaEventSynchronize(stop));

    float gpu_kernel_time = 0;
    checkCudaErrors(cudaEventElapsedTime(&gpu_kernel_time, start, stop));
    printf("GPU Kernel Time (computation only): %.3f ms\n", gpu_kernel_time);
    
    // ==================== VERIFICATION ====================
    printf("\n--- Verification ---\n");
    bool correct = true;
    for (int i = 0; i < n; i++) {
        if (h_c_cpu[i] != h_c_gpu[i]) {
            printf("Mismatch at index %d: CPU=%.2f, GPU=%.2f\n", 
                   i, h_c_cpu[i], h_c_gpu[i]);
            correct = false;
            break;
        }
    }
    
    if (correct) {
        printf("✓ Results match! Both CPU and GPU computed correctly.\n");
    }
    
    // ==================== PERFORMANCE ANALYSIS ====================
    printf("\n--- Performance Analysis ---\n");
    float speedup_total = cpu_time / gpu_time_total;
    float speedup_kernel = cpu_time / gpu_kernel_time;
    
    printf("Speedup (vs CPU): %.2fx\n", speedup_total);
    printf("Speedup (kernel only): %.2fx\n", speedup_kernel);
    
    if (speedup_total < 1.0) {
        printf("\n⚠ Note: GPU is slower due to memory transfer overhead.\n");
        printf("   For small arrays, CPU is often faster.\n");
        printf("   Try increasing array size to see GPU shine!\n");
    } else {
        printf("\n✓ GPU is %.2fx faster than CPU!\n", speedup_total);
    }
    
    // Calculate throughput
    double elements_per_sec_gpu = (n / (gpu_kernel_time / 1000.0)) / 1e9;
    printf("\nGPU Throughput: %.2f billion elements/second\n", elements_per_sec_gpu);
    
    // ==================== CLEANUP ====================
    checkCudaErrors(cudaFree(d_a));
    checkCudaErrors(cudaFree(d_b));
    checkCudaErrors(cudaFree(d_c));
    free(h_a);
    free(h_b);
    free(h_c_cpu);
    free(h_c_gpu);
    checkCudaErrors(cudaEventDestroy(start));
    checkCudaErrors(cudaEventDestroy(stop));
    
    return 0;
}
