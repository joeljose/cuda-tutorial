# Exercise 06: Image Processing Patterns

## Objective

Learn advanced image processing patterns including convolution, filters, shared memory optimization, and handling edge cases.

## What You'll Learn

- Convolution kernels (blur, sharpen, edge detection)
- Using shared memory for tile-based processing
- Handling image borders (clamping, mirroring, wrapping)
- Separable convolutions for optimization
- Multi-pass image processing
- Performance optimization techniques

## Concepts Covered

### Convolution

Convolution applies a kernel (small matrix) to each pixel:

```cpp
// 3x3 Gaussian blur kernel
float kernel[3][3] = {
    {1, 2, 1},
    {2, 4, 2},
    {1, 2, 1}
};  // Sum = 16

// For each pixel
for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
        int nx = x + dx;
        int ny = y + dy;
        sum += image[ny * width + nx] * kernel[dy+1][dx+1];
    }
}
output[idx] = sum / 16;  // Normalize
```

### Tile-Based Processing with Shared Memory

```cpp
__global__ void tileConvolution(float *input, float *output, int width, int height) {
    // Shared memory tile (larger than block for halo)
    __shared__ float tile[TILE_H + 2][TILE_W + 2];

    // Load tile from global memory (including halo)
    // ... loading code ...

    __syncthreads();

    // Process using shared memory
    // Much faster than global memory accesses
}
```

### Border Handling

Different strategies:

1. **Clamp**: Use edge pixel values
   ```cpp
   int safe_x = min(max(x, 0), width - 1);
   ```

2. **Mirror**: Reflect at boundary
   ```cpp
   int safe_x = x < 0 ? -x : (x >= width ? 2*width - x - 2 : x);
   ```

3. **Wrap**: Periodic boundary
   ```cpp
   int safe_x = (x + width) % width;
   ```

4. **Zero**: Use 0 for out-of-bounds

## Common Patterns

### Separable Filters

Many 2D filters can be split into two 1D operations:

```
Gaussian 3x3:          Horizontal pass:      Vertical pass:
[1 2 1]       =        [1 2 1]    *    [1]
[2 4 2]                                 [2]
[1 2 1]                                 [1]
```

**Advantage**: O(N) per pixel instead of O(N²)

### Multi-Pass Processing

Complex effects built from simple operations:
1. Blur → 2. Edge detection → 3. Threshold

Each pass is a separate kernel launch.

## Building and Running

```bash
./build.sh
./run.sh
```

Output files may include:
- `blur.pgm` - Blurred image
- `edges.pgm` - Edge detection result
- `sharpen.pgm` - Sharpened image

## Performance Optimization

1. **Use shared memory**:
   - Load tile once, use multiple times
   - Dramatically reduces global memory traffic

2. **Separable convolutions**:
   - Split 2D convolution into two 1D
   - O(N*M) → O(N+M) operations per pixel

3. **Texture memory**:
   - Hardware-accelerated filtering and interpolation
   - Automatic caching and border handling

4. **Constant memory**:
   - Store convolution kernels in constant memory
   - Cached, broadcast to all threads

## Experiments

1. **Different kernels**:
   - Edge detection: Sobel, Prewitt
   - Sharpening: Laplacian
   - Emboss, motion blur

2. **Kernel sizes**:
   - 3x3, 5x5, 7x7 convolutions
   - Measure performance impact

3. **Compare approaches**:
   - Naive global memory
   - Shared memory tiling
   - Separable convolution
   - Texture memory

4. **Real-time processing**:
   - Process video frames
   - Measure FPS

## Applications

- **Computer vision**: Feature detection, image segmentation
- **Photography**: Filters, effects, enhancement
- **Medical imaging**: Noise reduction, feature enhancement
- **Scientific visualization**: Data filtering and analysis

## Key Takeaways

- Convolution is core image processing operation
- Shared memory critical for performance
- Border handling strategy affects results
- Separable filters save computation
- GPU can process high-resolution images in real-time

## Congratulations!

You've completed the CUDA Programming Tutorial! You now understand:
- Basic CUDA programming model
- Memory management and optimization
- Thread hierarchy and synchronization
- Real-world GPU-accelerated applications

Continue learning by exploring:
- CUDA libraries: cuBLAS, cuFFT, cuDNN
- Advanced optimizations: warp-level primitives, tensor cores
- Multi-GPU programming
- CUDA + Deep Learning frameworks
