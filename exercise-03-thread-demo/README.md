# Exercise 03: Thread Hierarchy Demo

## Objective

Understand CUDA's thread organization: threads, blocks, and grids, and how to use thread IDs for parallel computation.

## What You'll Learn

- CUDA's 3-level thread hierarchy
- Thread indexing in 1D, 2D, and 3D configurations
- Built-in variables: `threadIdx`, `blockIdx`, `blockDim`, `gridDim`
- Mapping threads to data elements
- Choosing appropriate grid and block dimensions

## Concepts Covered

### Thread Hierarchy

CUDA organizes threads in a 3-level hierarchy:

```
Grid
└─ Blocks (can be 1D, 2D, or 3D array)
   └─ Threads (can be 1D, 2D, or 3D array)
```

### Built-in Variables

- **`threadIdx.x/y/z`**: Thread's position within its block
- **`blockIdx.x/y/z`**: Block's position within the grid
- **`blockDim.x/y/z`**: Number of threads per block (in each dimension)
- **`gridDim.x/y/z`**: Number of blocks in the grid (in each dimension)

### Calculating Global Thread ID

**1D Grid/Block:**
```cpp
int tid = blockIdx.x * blockDim.x + threadIdx.x;
```

**2D Grid/Block:**
```cpp
int x = blockIdx.x * blockDim.x + threadIdx.x;
int y = blockIdx.y * blockDim.y + threadIdx.y;
int tid = y * width + x;  // For row-major layout
```

## Building and Running

```bash
./build.sh
./run.sh
```

## Expected Output

The demo will show thread IDs and how they map to data for different configurations:
- 1D thread blocks
- 2D thread blocks
- Different block sizes

## Experiments

1. **Change block size**:
   - Try powers of 2: 64, 128, 256, 512, 1024
   - Maximum is usually 1024 threads per block

2. **Try 2D blocks**:
   - `dim3 threads(16, 16)` for image processing
   - `dim3 threads(32, 32)` - won't work! (32*32 = 1024, but may exceed shared memory)

3. **Visualize thread mapping**:
   - Print thread IDs to see patterns
   - Understand memory access patterns

## Key Takeaways

- Threads are organized in blocks, blocks in grids
- Thread hierarchy provides flexibility in problem mapping
- Block size affects occupancy and performance
- 2D/3D indexing natural for images and volumes

## Next Steps

[Exercise 04: CUDA Concepts](../exercise-04-concepts-demo/) - Deep dive into memory hierarchy, synchronization, and advanced CUDA features.
