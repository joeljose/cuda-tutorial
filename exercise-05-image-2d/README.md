# Exercise 05: 2D Image Processing

## Objective

Learn to work with 2D data on the GPU, process images using CUDA kernels, and understand 2D thread/block indexing.

## What You'll Learn

- 2D thread block configuration
- Processing image pixels in parallel
- Reading and writing image files (PGM format)
- Common image operations: grayscale, blur, edge detection
- Boundary handling in image processing
- Row-major vs column-major memory layout

## Concepts Covered

### 2D Thread Configuration

```cpp
// Define 2D block size
dim3 threadsPerBlock(16, 16);  // 256 threads total

// Calculate grid size
dim3 blocksPerGrid(
    (width + threadsPerBlock.x - 1) / threadsPerBlock.x,
    (height + threadsPerBlock.y - 1) / threadsPerBlock.y
);

// Launch kernel
processImage<<<blocksPerGrid, threadsPerBlock>>>(image, width, height);
```

### 2D Indexing

```cpp
__global__ void processImage(unsigned char *img, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Check boundaries
    if (x < width && y < height) {
        int idx = y * width + x;  // Row-major indexing
        img[idx] = processPixel(img[idx]);
    }
}
```

### Boundary Handling

Always check if thread is within image bounds:
```cpp
if (x < width && y < height) {
    // Process pixel
}
```

For filters that access neighbors, also check neighbor bounds.

## Image Operations

This exercise may demonstrate:

1. **Grayscale conversion**: RGB to grayscale
2. **Image inversion**: 255 - pixel value
3. **Brightness adjustment**: Add/multiply pixel values
4. **Simple blur**: Average neighboring pixels
5. **Edge detection**: Sobel or simple gradient

## Building and Running

```bash
./build.sh
./run.sh
```

Check the output image:
```bash
# PGM files can be viewed with:
# - ImageMagick: display output.pgm
# - GIMP: gimp output.pgm
# - Or convert: convert output.pgm output.png
```

## Expected Output

- Processed image file: `output.pgm`
- Timing information for GPU processing
- Verification that all pixels were processed correctly

## PGM Image Format

Simple grayscale image format:
```
P5
width height
255
<binary pixel data>
```

Easy to read/write, good for learning without external libraries.

## Experiments

1. **Different block sizes**:
   - `(8, 8)`, `(16, 16)`, `(32, 32)`
   - Measure performance differences

2. **Different operations**:
   - Implement threshold: `pixel > 128 ? 255 : 0`
   - Implement blur with different kernel sizes

3. **Larger images**:
   - Create larger test images
   - Observe GPU speedup

4. **Shared memory optimization**:
   - Load tile to shared memory
   - Reduce global memory accesses for filters

## Key Takeaways

- 2D thread indexing is natural for image processing
- Always check boundaries (x < width && y < height)
- Row-major layout: `index = y * width + x`
- GPU excels at embarrassingly parallel pixel operations

## Next Steps

[Exercise 06: Image Processing Patterns](../exercise-06-image-patterns/) - Explore advanced image processing patterns and optimizations.
