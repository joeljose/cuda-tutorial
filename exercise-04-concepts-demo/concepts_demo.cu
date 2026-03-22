#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

// Error checking macro
#define checkCudaErrors(err) __checkCudaErrors(err, __FILE__, __LINE__)
inline void __checkCudaErrors(cudaError_t err, const char *file, const int line) {
    if (cudaSuccess != err) {
        fprintf(stderr, "CUDA error at %s:%d — %s\n", file, line, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}

// Kernel that shows which threads are working vs idle
__global__ void showThreadActivity(int *data, int n) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (id < n) {
        data[id] = id;  // Working thread
        if (id < 20) {  // Only first 20 threads print
            printf("Thread %3d: WORKING (blockIdx=%d, threadIdx=%d)\n", 
                   id, blockIdx.x, threadIdx.x);
        }
    } else {
        // This thread is idle
        if (id < blockDim.x + 20) {  // Print some idle threads
            printf("Thread %3d: IDLE    (blockIdx=%d, threadIdx=%d)\n",
                   id, blockIdx.x, threadIdx.x);
        }
    }
}

// Kernel demonstrating 2D indexing
__global__ void show2D() {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    // Only print from a few threads
    if (x < 4 && y < 4) {
        printf("2D Thread at (%d,%d): blockIdx=(%d,%d), threadIdx=(%d,%d)\n",
               x, y, blockIdx.x, blockIdx.y, threadIdx.x, threadIdx.y);
    }
}

// Kernel that shows warp behavior
__global__ void showWarps() {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    int warpId = threadIdx.x / 32;  // Which warp am I in?
    int laneId = threadIdx.x % 32;  // Position within warp
    
    // Print first thread of each warp
    if (laneId == 0) {
        printf("Warp %d starts at thread %d (global id: %d)\n", 
               warpId, threadIdx.x, id);
    }
}

void printSeparator() {
    printf("\n========================================\n");
}

void demonstrateCeilingDivision() {
    printf("DEMONSTRATION 1: CEILING DIVISION\n");
    printSeparator();
    
    printf("Problem: How many blocks do we need?\n\n");
    
    int examples[][2] = {
        {1000, 256},  // Needs rounding up
        {1024, 256},  // Exactly divisible
        {100, 256},   // Small array
        {500, 128},   // Different block size
        {10, 256},    // Very small
    };
    
    for (int i = 0; i < 5; i++) {
        int n = examples[i][0];
        int threads = examples[i][1];
        
        // Regular division (WRONG!)
        int blocksWrong = n / threads;
        
        // Ceiling division (CORRECT!)
        int blocksRight = (n + threads - 1) / threads;
        
        printf("Array size: %4d, Threads per block: %3d\n", n, threads);
        printf("  Regular division:  %d / %d = %d blocks\n", n, threads, blocksWrong);
        printf("  → Covers: %d * %d = %d elements ", blocksWrong, threads, blocksWrong * threads);
        if (blocksWrong * threads < n) {
            printf("❌ MISSING %d ELEMENTS!\n", n - blocksWrong * threads);
        } else {
            printf("✓\n");
        }
        
        printf("  Ceiling division: (%d + %d - 1) / %d = %d blocks\n", 
               n, threads, threads, blocksRight);
        printf("  → Covers: %d * %d = %d elements ✓\n", blocksRight, threads, blocksRight * threads);
        printf("  → Idle threads: %d\n\n", blocksRight * threads - n);
    }
}

void demonstrateWarps() {
    printf("\nDEMONSTRATION 2: WARPS (Groups of 32 threads)\n");
    printSeparator();
    
    printf("GPU executes threads in groups of 32 called 'warps'\n\n");
    
    int threadCounts[] = {32, 64, 100, 128, 256};
    
    for (int i = 0; i < 5; i++) {
        int threads = threadCounts[i];
        int warps = (threads + 31) / 32;  // Ceiling division!
        int wastedThreadSlots = (warps * 32) - threads;
        float efficiency = (float)threads / (warps * 32) * 100;
        
        printf("Threads per block: %3d\n", threads);
        printf("  Warps needed: %d\n", warps);
        printf("  Warp capacity: %d thread slots\n", warps * 32);
        printf("  Wasted slots: %d\n", wastedThreadSlots);
        printf("  Efficiency: %.1f%%", efficiency);
        
        if (threads % 32 == 0) {
            printf(" ✓ OPTIMAL (multiple of 32)\n");
        } else {
            printf(" ⚠ Not optimal\n");
        }
        printf("\n");
    }
    
    printf("Best choices: 32, 64, 128, 256, 512, 1024\n");
    printf("(All are multiples of 32)\n");
}

void demonstrate2DLayout() {
    printf("\nDEMONSTRATION 3: 2D THREAD LAYOUT\n");
    printSeparator();
    
    printf("Launching kernel with 2D layout:\n");
    printf("Blocks: (2, 2) means 2×2 = 4 blocks\n");
    printf("Threads: (2, 2) means 2×2 = 4 threads per block\n");
    printf("Total: 4 blocks × 4 threads = 16 threads\n\n");
    
    dim3 blocks(2, 2);      // 2×2 grid of blocks
    dim3 threads(2, 2);     // 2×2 threads per block
    
    show2D<<<blocks, threads>>>();
    checkCudaErrors(cudaGetLastError());
    checkCudaErrors(cudaDeviceSynchronize());
    
    printf("\nUse 2D layout for images/matrices to make indexing easier!\n");
}

void demonstrateSmallArray() {
    printf("\nDEMONSTRATION 4: SMALL ARRAY (N < threadsPerBlock)\n");
    printSeparator();
    
    int n = 100;
    int threadsPerBlock = 256;
    int blocks = (n + threadsPerBlock - 1) / threadsPerBlock;
    
    printf("Array size: %d\n", n);
    printf("Threads per block: %d\n", threadsPerBlock);
    printf("Blocks: (%d + %d - 1) / %d = %d\n\n", 
           n, threadsPerBlock, threadsPerBlock, blocks);
    
    printf("What happens:\n");
    printf("- Threads 0-%d will WORK\n", n-1);
    printf("- Threads %d-%d will be IDLE\n", n, threadsPerBlock-1);
    printf("- Utilization: %d/%d = %.1f%%\n\n", n, threadsPerBlock, 
           (float)n/threadsPerBlock * 100);
    
    printf("Showing first 20 working threads and some idle threads:\n\n");
    
    int *d_data;
    checkCudaErrors(cudaMalloc(&d_data, n * sizeof(int)));

    showThreadActivity<<<blocks, threadsPerBlock>>>(d_data, n);
    checkCudaErrors(cudaGetLastError());
    checkCudaErrors(cudaDeviceSynchronize());
    
    printf("\nIs this wasteful? Not really!\n");
    printf("- Only %d threads idle (small waste)\n", threadsPerBlock - n);
    printf("- Simpler code (same kernel for any size)\n");
    printf("- Memory transfer dominates time anyway\n");
    
    checkCudaErrors(cudaFree(d_data));
}

void demonstrateWarpExecution() {
    printf("\nDEMONSTRATION 5: WARP EXECUTION\n");
    printSeparator();
    
    printf("Threads execute in groups of 32 (warps)\n");
    printf("Block with 256 threads = 8 warps\n\n");
    
    showWarps<<<1, 256>>>();
    checkCudaErrors(cudaGetLastError());
    checkCudaErrors(cudaDeviceSynchronize());
}

int main() {
    printf("╔════════════════════════════════════════╗\n");
    printf("║  CUDA CONCEPTS - INTERACTIVE DEMOS    ║\n");
    printf("╚════════════════════════════════════════╝\n");
    
    // Demo 1: Ceiling division
    demonstrateCeilingDivision();
    
    // Demo 2: Warps
    demonstrateWarps();
    
    // Demo 3: 2D layout
    demonstrate2DLayout();
    
    // Demo 4: Small array
    demonstrateSmallArray();
    
    // Demo 5: Warp execution
    demonstrateWarpExecution();
    
    printSeparator();
    printf("\n✅ ALL DEMONSTRATIONS COMPLETE!\n\n");
    
    printf("KEY TAKEAWAYS:\n");
    printf("1. Use (n + threads - 1) / threads for ceiling division\n");
    printf("2. Threads come in X, Y, Z dimensions for multi-dimensional data\n");
    printf("3. Use multiples of 32 threads per block (for warp efficiency)\n");
    printf("4. Small arrays with idle threads are OK (simple and fast enough)\n");
    printf("5. Recommended: 256 threads per block for most cases\n\n");
    
    return 0;
}
