#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <math.h>

// Error checking macro
#define checkCudaErrors(err) __checkCudaErrors(err, __FILE__, __LINE__)
inline void __checkCudaErrors(cudaError_t err, const char *file, const int line) {
    if (cudaSuccess != err) {
        fprintf(stderr, "CUDA error at %s:%d — %s\n", file, line, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}

// Kernel that creates gradient within each block
__global__ void createBlockGradient(unsigned char *image, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x < width && y < height) {
        int index = y * width + x;
        
        // Base value for this block
        int blockBase = ((blockIdx.x * 7 + blockIdx.y * 13) * 11) % 200;
        
        // Add gradient based on thread position within block
        int gradientX = (threadIdx.x * 55) / blockDim.x;  // 0-55
        int gradientY = (threadIdx.y * 55) / blockDim.y;  // 0-55
        
        int value = blockBase + gradientX + gradientY;
        if (value > 255) value = 255;
        
        image[index] = (unsigned char)value;
    }
}

// Kernel showing thread IDs within blocks
__global__ void visualizeThreadIds(unsigned char *image, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x < width && y < height) {
        int index = y * width + x;
        
        // Visualize thread position within block
        // Make a gradient from top-left to bottom-right of each block
        float tx = (float)threadIdx.x / (blockDim.x - 1);  // 0.0 to 1.0
        float ty = (float)threadIdx.y / (blockDim.y - 1);  // 0.0 to 1.0
        
        int value = (int)((tx + ty) * 127.5f);  // 0 to 255
        
        image[index] = (unsigned char)value;
    }
}

// Kernel creating a pattern based on distance from block center
__global__ void createRadialPattern(unsigned char *image, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x < width && y < height) {
        int index = y * width + x;
        
        // Calculate distance from center of block
        float centerX = (blockDim.x - 1) / 2.0f;
        float centerY = (blockDim.y - 1) / 2.0f;
        float dx = threadIdx.x - centerX;
        float dy = threadIdx.y - centerY;
        float distance = sqrtf(dx*dx + dy*dy);
        float maxDist = sqrtf(centerX*centerX + centerY*centerY);
        
        // Base color per block
        int blockColor = ((blockIdx.x + blockIdx.y) * 31) % 256;
        
        // Modify based on distance (create circular pattern)
        int distValue = (int)((distance / maxDist) * 128);
        int value = (blockColor + distValue) % 256;
        
        image[index] = (unsigned char)value;
    }
}

// Kernel showing detailed block information with labels
__global__ void createLabeledBlocks(unsigned char *image, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x < width && y < height) {
        int index = y * width + x;
        
        // Each block gets unique color
        int blockNum = blockIdx.y * gridDim.x + blockIdx.x;
        int blockColor = (blockNum * 7) % 200 + 55;
        
        // Draw block borders in white (thicker - 2 pixels)
        bool isBorder = (threadIdx.x < 2 || threadIdx.y < 2 || 
                        threadIdx.x >= blockDim.x - 2 || 
                        threadIdx.y >= blockDim.y - 2);
        
        // Draw cross in center to show block center
        bool isCenterCross = ((threadIdx.x == blockDim.x/2 || 
                              threadIdx.y == blockDim.y/2) &&
                             (threadIdx.x >= blockDim.x/2 - 2 && 
                              threadIdx.x <= blockDim.x/2 + 2 &&
                              threadIdx.y >= blockDim.y/2 - 2 && 
                              threadIdx.y <= blockDim.y/2 + 2));
        
        if (isBorder) {
            image[index] = 255;  // White border
        } else if (isCenterCross) {
            image[index] = 0;    // Black cross at center
        } else {
            image[index] = (unsigned char)blockColor;
        }
    }
}

void savePGM(const char *filename, unsigned char *image, int width, int height) {
    FILE *fp = fopen(filename, "wb");
    if (!fp) {
        printf("Error: Could not open file %s\n", filename);
        return;
    }
    
    fprintf(fp, "P5\n%d %d\n255\n", width, height);
    fwrite(image, sizeof(unsigned char), width * height, fp);
    fclose(fp);
    
    printf("✓ Saved: %s\n", filename);
}

int main() {
    printf("╔═══════════════════════════════════════════╗\n");
    printf("║   ADVANCED 2D IMAGE PATTERNS             ║\n");
    printf("║   32×32 Blocks, 1024×1024 Image          ║\n");
    printf("╚═══════════════════════════════════════════╝\n\n");
    
    const int width = 1024;
    const int height = 1024;
    const size_t imageSize = width * height * sizeof(unsigned char);
    
    dim3 threadsPerBlock(32, 32);
    dim3 blocksPerGrid(
        (width + 31) / 32,   // = 32 blocks
        (height + 31) / 32   // = 32 blocks
    );
    
    printf("Configuration:\n");
    printf("  Image: %d × %d pixels\n", width, height);
    printf("  Block size: %d × %d threads = %d threads/block\n", 
           threadsPerBlock.x, threadsPerBlock.y, 
           threadsPerBlock.x * threadsPerBlock.y);
    printf("  Grid size: %d × %d blocks = %d total blocks\n", 
           blocksPerGrid.x, blocksPerGrid.y,
           blocksPerGrid.x * blocksPerGrid.y);
    printf("  Each block processes a %d×%d pixel region\n\n",
           threadsPerBlock.x, threadsPerBlock.y);
    
    // Allocate memory
    unsigned char *h_image = (unsigned char*)malloc(imageSize);
    if (h_image == NULL) {
        fprintf(stderr, "Failed to allocate host memory!\n");
        exit(EXIT_FAILURE);
    }
    unsigned char *d_image;
    checkCudaErrors(cudaMalloc(&d_image, imageSize));
    
    printf("Generating images...\n\n");
    
    // Image 1: Block gradient
    printf("1. Block gradient pattern\n");
    printf("   Each block has a different base color + internal gradient\n");
    createBlockGradient<<<blocksPerGrid, threadsPerBlock>>>(d_image, width, height);
    checkCudaErrors(cudaGetLastError());
    checkCudaErrors(cudaDeviceSynchronize());
    checkCudaErrors(cudaMemcpy(h_image, d_image, imageSize, cudaMemcpyDeviceToHost));
    savePGM("pattern1_block_gradient.pgm", h_image, width, height);

    // Image 2: Thread ID visualization
    printf("\n2. Thread position gradient\n");
    printf("   Shows threadIdx gradient within each block\n");
    visualizeThreadIds<<<blocksPerGrid, threadsPerBlock>>>(d_image, width, height);
    checkCudaErrors(cudaGetLastError());
    checkCudaErrors(cudaDeviceSynchronize());
    checkCudaErrors(cudaMemcpy(h_image, d_image, imageSize, cudaMemcpyDeviceToHost));
    savePGM("pattern2_thread_gradient.pgm", h_image, width, height);

    // Image 3: Radial pattern
    printf("\n3. Radial pattern within blocks\n");
    printf("   Circular gradient from center of each block\n");
    createRadialPattern<<<blocksPerGrid, threadsPerBlock>>>(d_image, width, height);
    checkCudaErrors(cudaGetLastError());
    checkCudaErrors(cudaDeviceSynchronize());
    checkCudaErrors(cudaMemcpy(h_image, d_image, imageSize, cudaMemcpyDeviceToHost));
    savePGM("pattern3_radial.pgm", h_image, width, height);

    // Image 4: Labeled blocks with crosses
    printf("\n4. Blocks with borders and center markers\n");
    printf("   White borders and black crosses at block centers\n");
    createLabeledBlocks<<<blocksPerGrid, threadsPerBlock>>>(d_image, width, height);
    checkCudaErrors(cudaGetLastError());
    checkCudaErrors(cudaDeviceSynchronize());
    checkCudaErrors(cudaMemcpy(h_image, d_image, imageSize, cudaMemcpyDeviceToHost));
    savePGM("pattern4_labeled_blocks.pgm", h_image, width, height);

    // Cleanup
    checkCudaErrors(cudaFree(d_image));
    free(h_image);
    
    printf("\n╔═══════════════════════════════════════════╗\n");
    printf("║   ✅ SUCCESS! 4 images generated          ║\n");
    printf("╚═══════════════════════════════════════════╝\n\n");
    
    printf("📁 Generated files:\n");
    printf("  pattern1_block_gradient.pgm\n");
    printf("  pattern2_thread_gradient.pgm\n");
    printf("  pattern3_radial.pgm\n");
    printf("  pattern4_labeled_blocks.pgm\n\n");
    
    printf("🔍 What to observe:\n");
    printf("  • Each 32×32 pixel square is one CUDA block\n");
    printf("  • Total of 32×32 = 1,024 blocks across the image\n");
    printf("  • Each block has 32×32 = 1,024 threads\n");
    printf("  • All threads in a block can see the same pattern\n\n");
    
    printf("💡 Key Concepts Demonstrated:\n");
    printf("  ✓ 2D thread indexing (threadIdx.x, threadIdx.y)\n");
    printf("  ✓ 2D block indexing (blockIdx.x, blockIdx.y)\n");
    printf("  ✓ Block dimensions (blockDim.x, blockDim.y)\n");
    printf("  ✓ Mapping 2D coordinates to 1D array index\n");
    printf("  ✓ Creating patterns based on thread position\n\n");
    
    printf("🖼️  To view:\n");
    printf("  • Linux: eog pattern1_block_gradient.pgm\n");
    printf("  • Convert: convert pattern1_block_gradient.pgm output.png\n");
    printf("  • Or use any PGM-compatible image viewer\n\n");
    
    return 0;
}
