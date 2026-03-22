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

// Kernel that creates a grayscale image where each block has the same value
__global__ void createBlockImage(unsigned char *image, int width, int height) {
    // Calculate 2D position of this thread
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    // Make sure we're within image bounds
    if (x < width && y < height) {
        // Convert 2D coordinates to 1D array index
        int index = y * width + x;
        
        // Assign grayscale value based on block ID
        // All threads in the same block will have the same value!
        
        // Method 1: Simple pattern based on block position
        int blockValue = ((blockIdx.x + blockIdx.y) * 8) % 256;
        
        image[index] = (unsigned char)blockValue;
    }
}

// Kernel with different visualization - checkerboard pattern
__global__ void createCheckerboard(unsigned char *image, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x < width && y < height) {
        int index = y * width + x;
        
        // Checkerboard: alternate blocks between black and white
        if ((blockIdx.x + blockIdx.y) % 2 == 0) {
            image[index] = 255;  // White
        } else {
            image[index] = 0;    // Black
        }
    }
}

// Kernel that shows block boundaries clearly
__global__ void createBlockBoundaries(unsigned char *image, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x < width && y < height) {
        int index = y * width + x;
        
        // Each block gets a unique grayscale value
        int blockNum = blockIdx.y * gridDim.x + blockIdx.x;
        int baseValue = (blockNum * 3) % 200 + 50;  // Values from 50-250
        
        // Draw borders: first/last row/column of each block in white
        if (threadIdx.x == 0 || threadIdx.y == 0 || 
            threadIdx.x == blockDim.x - 1 || threadIdx.y == blockDim.y - 1) {
            image[index] = 255;  // White border
        } else {
            image[index] = (unsigned char)baseValue;  // Block color
        }
    }
}

// Save image as PGM (Portable GrayMap) - simple format, no library needed
void savePGM(const char *filename, unsigned char *image, int width, int height) {
    FILE *fp = fopen(filename, "wb");
    if (!fp) {
        printf("Error: Could not open file %s\n", filename);
        return;
    }
    
    // PGM header
    fprintf(fp, "P5\n");           // Magic number for binary PGM
    fprintf(fp, "%d %d\n", width, height);
    fprintf(fp, "255\n");          // Max grayscale value
    
    // Write pixel data
    fwrite(image, sizeof(unsigned char), width * height, fp);
    
    fclose(fp);
    printf("✓ Image saved as %s\n", filename);
    printf("  (Open with image viewer or convert to PNG with: convert %s output.png)\n", filename);
}

void printImageInfo(int width, int height, dim3 blockSize, dim3 gridSize) {
    printf("\n📊 IMAGE AND GRID INFORMATION:\n");
    printf("================================\n");
    printf("Image size: %d × %d pixels\n", width, height);
    printf("Total pixels: %d\n\n", width * height);
    
    printf("Block size (threads per block):\n");
    printf("  X dimension: %d threads\n", blockSize.x);
    printf("  Y dimension: %d threads\n", blockSize.y);
    printf("  Total per block: %d × %d = %d threads\n\n", 
           blockSize.x, blockSize.y, blockSize.x * blockSize.y);
    
    printf("Grid size (number of blocks):\n");
    printf("  X dimension: %d blocks\n", gridSize.x);
    printf("  Y dimension: %d blocks\n", gridSize.y);
    printf("  Total blocks: %d × %d = %d blocks\n\n", 
           gridSize.x, gridSize.y, gridSize.x * gridSize.y);
    
    printf("Total threads: %d blocks × %d threads = %d threads\n",
           gridSize.x * gridSize.y, blockSize.x * blockSize.y,
           gridSize.x * gridSize.y * blockSize.x * blockSize.y);
    
    printf("\n🎨 VISUALIZATION:\n");
    printf("================================\n");
    printf("Each %d×%d pixel block is processed by one CUDA block\n", 
           blockSize.x, blockSize.y);
    printf("All pixels in a block will have the SAME grayscale value\n");
    printf("This lets you SEE the block structure!\n\n");
}

void printGridVisualization(dim3 gridSize, dim3 blockSize) {
    printf("Grid Layout (each square is one block):\n\n");
    
    printf("     ");
    for (int x = 0; x < gridSize.x && x < 16; x++) {
        printf("%2d ", x);
    }
    if (gridSize.x > 16) printf("...");
    printf("\n");
    
    for (int y = 0; y < gridSize.y && y < 16; y++) {
        printf("%2d   ", y);
        for (int x = 0; x < gridSize.x && x < 16; x++) {
            printf("[·]");
        }
        if (gridSize.x > 16) printf("...");
        printf("\n");
    }
    if (gridSize.y > 16) {
        printf("...\n");
    }
    
    printf("\nEach [·] represents one %d×%d pixel block\n", blockSize.x, blockSize.y);
    printf("Total: %d × %d = %d blocks\n\n", gridSize.x, gridSize.y, 
           gridSize.x * gridSize.y);
}

int main() {
    printf("╔═══════════════════════════════════════════╗\n");
    printf("║   CUDA 2D IMAGE GENERATION                ║\n");
    printf("║   Visualizing Block Structure             ║\n");
    printf("╚═══════════════════════════════════════════╝\n");
    
    // Image parameters
    const int width = 1024;
    const int height = 1024;
    const size_t imageSize = width * height * sizeof(unsigned char);
    
    // Block size: 32x32 threads per block
    dim3 threadsPerBlock(32, 32);
    
    // Calculate grid size (number of blocks needed)
    dim3 blocksPerGrid(
        (width + threadsPerBlock.x - 1) / threadsPerBlock.x,
        (height + threadsPerBlock.y - 1) / threadsPerBlock.y
    );
    
    // Print information
    printImageInfo(width, height, threadsPerBlock, blocksPerGrid);
    printGridVisualization(blocksPerGrid, threadsPerBlock);
    
    // Allocate host memory
    unsigned char *h_image = (unsigned char*)malloc(imageSize);
    if (h_image == NULL) {
        fprintf(stderr, "Failed to allocate host memory!\n");
        exit(EXIT_FAILURE);
    }

    // Allocate device memory
    unsigned char *d_image;
    checkCudaErrors(cudaMalloc(&d_image, imageSize));
    
    printf("================================\n");
    printf("Generating images...\n\n");
    
    // ==================== IMAGE 1: Simple Block Pattern ====================
    printf("1️⃣  Generating simple block pattern...\n");
    createBlockImage<<<blocksPerGrid, threadsPerBlock>>>(d_image, width, height);
    checkCudaErrors(cudaGetLastError());
    checkCudaErrors(cudaDeviceSynchronize());

    // Copy back and save
    checkCudaErrors(cudaMemcpy(h_image, d_image, imageSize, cudaMemcpyDeviceToHost));
    savePGM("image1_blocks.pgm", h_image, width, height);
    
    // ==================== IMAGE 2: Checkerboard Pattern ====================
    printf("\n2️⃣  Generating checkerboard pattern...\n");
    createCheckerboard<<<blocksPerGrid, threadsPerBlock>>>(d_image, width, height);
    checkCudaErrors(cudaGetLastError());
    checkCudaErrors(cudaDeviceSynchronize());

    checkCudaErrors(cudaMemcpy(h_image, d_image, imageSize, cudaMemcpyDeviceToHost));
    savePGM("image2_checkerboard.pgm", h_image, width, height);
    
    // ==================== IMAGE 3: Block Boundaries ====================
    printf("\n3️⃣  Generating blocks with visible boundaries...\n");
    createBlockBoundaries<<<blocksPerGrid, threadsPerBlock>>>(d_image, width, height);
    checkCudaErrors(cudaGetLastError());
    checkCudaErrors(cudaDeviceSynchronize());

    checkCudaErrors(cudaMemcpy(h_image, d_image, imageSize, cudaMemcpyDeviceToHost));
    savePGM("image3_boundaries.pgm", h_image, width, height);
    
    // ==================== Demonstrate Thread Indexing ====================
    printf("\n================================\n");
    printf("📐 2D INDEXING EXAMPLE:\n");
    printf("================================\n");
    printf("For a pixel at position (100, 200):\n\n");
    
    int pixel_x = 100, pixel_y = 200;
    int block_x = pixel_x / threadsPerBlock.x;
    int block_y = pixel_y / threadsPerBlock.y;
    int thread_x = pixel_x % threadsPerBlock.x;
    int thread_y = pixel_y % threadsPerBlock.y;
    
    printf("Pixel coordinates: (%d, %d)\n", pixel_x, pixel_y);
    printf("  → Processed by Block (%d, %d)\n", block_x, block_y);
    printf("  → Thread (%d, %d) within that block\n\n", thread_x, thread_y);
    
    printf("Inside the kernel:\n");
    printf("  blockIdx.x = %d, blockIdx.y = %d\n", block_x, block_y);
    printf("  threadIdx.x = %d, threadIdx.y = %d\n", thread_x, thread_y);
    printf("  blockDim.x = %d, blockDim.y = %d\n", threadsPerBlock.x, threadsPerBlock.y);
    printf("\n");
    printf("  x = blockIdx.x * blockDim.x + threadIdx.x\n");
    printf("    = %d * %d + %d = %d ✓\n", block_x, threadsPerBlock.x, thread_x, pixel_x);
    printf("\n");
    printf("  y = blockIdx.y * blockDim.y + threadIdx.y\n");
    printf("    = %d * %d + %d = %d ✓\n", block_y, threadsPerBlock.y, thread_y, pixel_y);
    
    // Cleanup
    checkCudaErrors(cudaFree(d_image));
    free(h_image);
    
    printf("\n================================\n");
    printf("✅ SUCCESS!\n");
    printf("================================\n");
    printf("\nGenerated 3 images:\n");
    printf("  1. image1_blocks.pgm - Each block has unique grayscale\n");
    printf("  2. image2_checkerboard.pgm - Alternating black/white blocks\n");
    printf("  3. image3_boundaries.pgm - Blocks with white borders\n");
    printf("\nTo view:\n");
    printf("  - Linux: eog image1_blocks.pgm\n");
    printf("  - Convert to PNG: convert image1_blocks.pgm output.png\n");
    printf("  - Or open with any image viewer that supports PGM format\n\n");
    
    printf("💡 KEY INSIGHT:\n");
    printf("In the images, you can SEE the %d×%d pixel blocks!\n", 
           threadsPerBlock.x, threadsPerBlock.y);
    printf("Each visible square represents one CUDA block with %d threads.\n",
           threadsPerBlock.x * threadsPerBlock.y);
    
    return 0;
}
