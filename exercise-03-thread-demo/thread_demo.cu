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

// Kernel that prints information about each thread
__global__ void exploreThreads(int *data, int n) {
    // Calculate global thread ID
    int globalId = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Only process if within bounds
    if (globalId < n) {
        // Each thread writes its information
        data[globalId] = globalId;
        
        // Print from first few threads to see what's happening
        if (globalId < 12) {
            printf("Block %d, Thread %d → Global ID: %d → Processing data[%d]\n",
                   blockIdx.x, threadIdx.x, globalId, globalId);
        }
    }
}

// Kernel with detailed ID breakdown
__global__ void showThreadInfo() {
    int globalId = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Only print from a few threads
    if (globalId < 8) {
        printf("Global ID %d: blockIdx=%d, threadIdx=%d, blockDim=%d\n",
               globalId, blockIdx.x, threadIdx.x, blockDim.x);
        printf("  Formula: %d = %d * %d + %d\n",
               globalId, blockIdx.x, blockDim.x, threadIdx.x);
        printf("\n");
    }
}

void printSeparator() {
    printf("================================================\n");
}

int main() {
    printf("CUDA THREAD/BLOCK/GRID DEMONSTRATION\n");
    printSeparator();
    
    // ==================== EXAMPLE 1: Small Grid ====================
    printf("\n📌 EXAMPLE 1: Simple Launch\n");
    printf("Launch: <<<2 blocks, 4 threads>>>\n");
    printf("Total threads: 2 * 4 = 8\n\n");
    
    showThreadInfo<<<2, 4>>>();
    checkCudaErrors(cudaGetLastError());
    checkCudaErrors(cudaDeviceSynchronize());
    
    printSeparator();
    
    // ==================== EXAMPLE 2: Processing Array ====================
    printf("\n📌 EXAMPLE 2: Processing an Array\n");
    
    int n = 20;  // Array size
    int threadsPerBlock = 8;
    int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock;
    
    printf("Array size: %d elements\n", n);
    printf("Threads per block: %d\n", threadsPerBlock);
    printf("Blocks needed: (%d + %d - 1) / %d = %d blocks\n",
           n, threadsPerBlock, threadsPerBlock, blocksPerGrid);
    printf("Total threads: %d blocks * %d threads = %d threads\n",
           blocksPerGrid, threadsPerBlock, blocksPerGrid * threadsPerBlock);
    printf("\nFirst 12 threads will print their info:\n\n");
    
    // Allocate and launch
    int *d_data;
    checkCudaErrors(cudaMalloc(&d_data, n * sizeof(int)));

    exploreThreads<<<blocksPerGrid, threadsPerBlock>>>(d_data, n);
    checkCudaErrors(cudaGetLastError());
    checkCudaErrors(cudaDeviceSynchronize());

    // Copy back and verify
    int *h_data = (int*)malloc(n * sizeof(int));
    if (h_data == NULL) {
        fprintf(stderr, "Failed to allocate host memory!\n");
        exit(EXIT_FAILURE);
    }
    checkCudaErrors(cudaMemcpy(h_data, d_data, n * sizeof(int), cudaMemcpyDeviceToHost));
    
    printSeparator();
    printf("\n📊 RESULTS - Each thread processed one element:\n\n");
    
    for (int i = 0; i < n; i++) {
        int whichBlock = i / threadsPerBlock;
        int whichThread = i % threadsPerBlock;
        printf("data[%2d] = %2d (processed by Block %d, Thread %d)\n",
               i, h_data[i], whichBlock, whichThread);
    }
    
    printSeparator();
    
    // ==================== EXAMPLE 3: Different Configurations ====================
    printf("\n📌 EXAMPLE 3: Trying Different Configurations\n");
    printf("Same work (20 elements), different organization:\n\n");
    
    // Configuration A: 1 block, 20 threads
    printf("Config A: <<<1 block, 20 threads>>>\n");
    printf("  - All threads in ONE block\n");
    printf("  - Good for: small problems, when threads need to cooperate\n\n");
    
    // Configuration B: 2 blocks, 10 threads
    printf("Config B: <<<2 blocks, 10 threads>>>\n");
    printf("  - Threads split into 2 blocks\n");
    printf("  - Good for: moderate-sized problems\n\n");
    
    // Configuration C: 5 blocks, 4 threads
    printf("Config C: <<<5 blocks, 4 threads>>>\n");
    printf("  - Many small blocks\n");
    printf("  - Good for: when blocks are limited by shared memory\n\n");
    
    // Configuration D: 20 blocks, 1 thread (bad idea!)
    printf("Config D: <<<20 blocks, 1 thread>>> ⚠️ BAD IDEA!\n");
    printf("  - Way too many blocks for so few threads\n");
    printf("  - Wastes GPU resources\n\n");
    
    printSeparator();
    
    // ==================== PRACTICAL RULES ====================
    printf("\n💡 PRACTICAL RULES FOR CHOOSING BLOCK/GRID SIZE:\n\n");
    
    printf("1. Threads per block:\n");
    printf("   - Typical: 128, 256, or 512\n");
    printf("   - Must be multiple of 32 (warp size)\n");
    printf("   - Max: usually 1024 (check your GPU)\n\n");
    
    printf("2. Number of blocks:\n");
    printf("   - Calculate: (total_work + threads_per_block - 1) / threads_per_block\n");
    printf("   - This ensures you have enough threads for all work\n\n");
    
    printf("3. Example calculation:\n");
    printf("   Array size: 10,000\n");
    printf("   Threads per block: 256\n");
    printf("   Blocks needed: (10000 + 255) / 256 = 40 blocks\n");
    printf("   Total threads: 40 * 256 = 10,240 threads\n");
    printf("   (240 extra threads will be idle)\n\n");
    
    printSeparator();
    
    // ==================== VISUALIZATION ====================
    printf("\n🎨 VISUALIZATION OF THREAD ORGANIZATION:\n\n");
    printf("For <<<3 blocks, 4 threads>>>:\n\n");
    
    printf("GRID\n");
    printf("┌──────────────┐  ┌──────────────┐  ┌──────────────┐\n");
    printf("│   BLOCK 0    │  │   BLOCK 1    │  │   BLOCK 2    │\n");
    printf("│ ┌──┬──┬──┬──┐│  │ ┌──┬──┬──┬──┐│  │ ┌──┬──┬──┬──┐│\n");
    printf("│ │ 0│ 1│ 2│ 3││  │ │ 4│ 5│ 6│ 7││  │ │ 8│ 9│10│11││\n");
    printf("│ └──┴──┴──┴──┘│  │ └──┴──┴──┴──┘│  │ └──┴──┴──┴──┘│\n");
    printf("│   threadIdx  │  │   threadIdx  │  │   threadIdx  │\n");
    printf("│   0  1  2  3 │  │   0  1  2  3 │  │   0  1  2  3 │\n");
    printf("└──────────────┘  └──────────────┘  └──────────────┘\n");
    printf(" blockIdx = 0      blockIdx = 1      blockIdx = 2\n\n");
    printf("Numbers in boxes = Global Thread IDs\n\n");
    
    printSeparator();
    
    // Cleanup
    checkCudaErrors(cudaFree(d_data));
    free(h_data);
    
    printf("\n✅ Demonstration complete!\n");
    printf("Key takeaway: Each thread gets a unique global ID to process unique data.\n");
    
    return 0;
}
