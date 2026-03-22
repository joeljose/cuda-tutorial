# Exercise 01: Vector Addition

## Objective

Learn the basics of CUDA programming by implementing parallel vector addition on the GPU.

## What You'll Learn

- Writing a CUDA kernel (`__global__` function)
- Allocating GPU memory with `cudaMalloc`
- Transferring data between CPU and GPU with `cudaMemcpy`
- Launching kernels with execution configuration `<<<blocks, threads>>>`
- Thread indexing in CUDA (`blockIdx`, `blockDim`, `threadIdx`)
- Timing GPU operations with CUDA events
- Proper resource cleanup

## Concepts Covered

### CUDA Kernel

A function that runs on the GPU, marked with `__global__`:

```cpp
__global__ void vectorAdd(float *a, float *b, float *c, int n) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        c[index] = a[index] + b[index];
    }
}
```

### Thread Indexing

Each thread computes its unique global index:
- `threadIdx.x` - Thread's index within its block (0 to blockDim.x-1)
- `blockIdx.x` - Block's index in the grid
- `blockDim.x` - Number of threads per block
- Global index = `blockIdx.x * blockDim.x + threadIdx.x`

### Memory Management

1. **Host memory**: `malloc()` for CPU
2. **Device memory**: `cudaMalloc()` for GPU
3. **Transfer**: `cudaMemcpy()` with direction flags:
   - `cudaMemcpyHostToDevice` - CPU to GPU
   - `cudaMemcpyDeviceToHost` - GPU to CPU

### Kernel Launch

```cpp
int threadsPerBlock = 256;
int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock;
vectorAdd<<<blocksPerGrid, threadsPerBlock>>>(d_a, d_b, d_c, n);
```

## Building and Running

### Build

```bash
./build.sh
```

Or manually:
```bash
make
```

### Run

```bash
./run.sh
```

Or manually:
```bash
./vector_add
```

### Clean

```bash
make clean
```

## Expected Output

```
Initializing arrays with 1000000 elements...
Copying data to GPU...
Launching kernel with 3907 blocks of 256 threads...
GPU computation time: X.XXX ms
Verifying results...
SUCCESS! All 1000000 elements computed correctly.
Each element: 1.0 + 2.0 = 3.0
```

## Code Structure

1. **Initialization**: Create and populate host arrays
2. **Memory allocation**: Allocate device memory
3. **Data transfer**: Copy data from host to device
4. **Kernel launch**: Execute vector addition on GPU
5. **Timing**: Measure GPU execution time
6. **Result transfer**: Copy results back to host
7. **Verification**: Check correctness
8. **Cleanup**: Free all memory

## Exercises

Try modifying the code:

1. **Change array size**: Experiment with different values of `n`
2. **Change threads per block**: Try 128, 256, 512, 1024
3. **Different operations**: Modify kernel for subtraction, multiplication, division
4. **Add CPU timing**: Compare GPU vs CPU performance
5. **Error checking**: Add `cudaGetLastError()` after kernel launch

## Common Issues

### Compilation Errors

- **Compute capability**: Adjust `-arch=sm_XX` in Makefile to match your GPU
- **Missing nvcc**: Ensure CUDA toolkit is installed

### Runtime Errors

- **Out of bounds**: Kernel includes bounds check `if (index < n)`
- **Memory issues**: Always check `cudaMalloc` return values
- **Wrong results**: Verify data transfer directions in `cudaMemcpy`

## Next Steps

Move to [Exercise 02: GPU vs CPU Performance](../exercise-02-gpu-vs-cpu/) to compare GPU and CPU performance for the same task.
