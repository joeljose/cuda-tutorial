# Exercise 07: Structured CUDA Project

## Objective

Learn how to organize a CUDA project for production use — multiple files, reusable utilities, error checking, and clean separation of concerns.

## What You'll Learn

- Splitting CUDA code across multiple files
- Writing reusable error checking macros
- Separating kernels from orchestration logic
- Multi-file compilation with `nvcc`
- When to use this structure vs single-file

## Why Structure Matters

In exercises 01-06, everything lived in a single `.cu` file. That works great for learning and small programs. But real CUDA projects have:

- Dozens of kernels
- Shared utility functions
- Multiple programs using the same GPU code
- Teams of developers working on different parts

This exercise shows the pattern used in production CUDA codebases.

## Project Structure

```
exercise-07-structured-project/
├── cuda_utils.h       # Reusable: error macros, GPU info
├── vector_ops.h       # Interface: what functions are available
├── vector_ops.cu      # Implementation: kernels + host functions
├── main.cu            # Entry point: orchestrates the pipeline
├── Makefile           # Multi-file build
├── build.sh
├── run.sh
└── README.md
```

### File Roles

| File | Role | Changes Often? |
|------|------|---------------|
| `cuda_utils.h` | Error checking, GPU queries | Rarely — copy to every project |
| `vector_ops.h` | Function declarations | When adding new operations |
| `vector_ops.cu` | Kernels + implementations | Most development happens here |
| `main.cu` | Program flow | When changing what the program does |

## Key Patterns

### 1. Error Checking Macro

The most important pattern in any CUDA project:

```cpp
#define checkCudaErrors(err) __checkCudaErrors(err, __FILE__, __LINE__)

inline void __checkCudaErrors(cudaError_t err, const char *file, const int line)
{
    if (cudaSuccess != err)
    {
        fprintf(stderr, "CUDA error at %s:%d — %s\n",
                file, line, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}
```

**Without this**, CUDA calls fail silently. You get wrong results with no indication of what went wrong. **Always use this.**

### 2. Kernel Launch Error Check

Kernel launches (`<<<>>>`) don't return `cudaError_t`, so they need a separate check:

```cpp
myKernel<<<blocks, threads>>>(args);
checkKernelErrors();  // Catches launch configuration errors
```

### 3. Separation of Concerns

```cpp
// main.cu — reads like plain English
auto [h_A, h_B, h_C] = allocateHostMemory(numElements);
auto [d_A, d_B, d_C] = allocateDeviceMemory(numElements);
copyToDevice(h_A, h_B, d_A, d_B, numElements);
launchVectorMultiply(d_A, d_B, d_C, numElements);
copyToHost(d_C, h_C, numElements);
verifyMultiply(h_A, h_B, h_C, numElements);
```

### 4. `__device__` Helper Functions

```cpp
__device__ float deviceMultiply(float a, float b)
{
    return a * b;
}
```

GPU-side helper functions, callable only from kernels or other `__device__` functions. Use these to keep kernels clean.

### 5. Multi-File Compilation

```makefile
# Compile each .cu to .o separately, then link
%.o: %.cu $(HEADERS)
    $(NVCC) $(NVCCFLAGS) -c $< -o $@

$(TARGET): $(OBJS)
    $(NVCC) $(NVCCFLAGS) $(OBJS) -o $(TARGET)
```

This means changing `main.cu` doesn't recompile `vector_ops.cu` — faster builds on large projects.

## Building and Running

```bash
./build.sh
./run.sh
```

### Overriding GPU Architecture

```bash
make ARCH=sm_89    # RTX 40-series
make ARCH=sm_86    # RTX 30-series
```

## Expected Output

```
========================================
  Structured CUDA Project Demo
  500000 elements per vector
========================================

[GPU Info]
GPU: NVIDIA GeForce RTX XXXX
  Compute capability: X.X
  SMs: XX
  Max threads/block: 1024
  Global memory: XXXX MB
  Shared memory/block: 48 KB

[Allocating Memory]
  Allocated 6.00 MB on host
  Allocated 6.00 MB on device

[Copying to Device]
  Copied input data to device

[Vector Multiplication: C = A * B]
  Launching multiply kernel: 1954 blocks x 256 threads
  Copied results back to host
  Multiply verification PASSED

[Vector Addition: C = A + B]
  Launching add kernel: 1954 blocks x 256 threads
  Copied results back to host
  Add verification PASSED

[Cleanup]
  Freed all memory
  Device reset complete

========================================
  All operations completed successfully!
========================================
```

## When to Use Each Style

| Single-file (exercises 01-06) | Multi-file (this exercise) |
|-------------------------------|---------------------------|
| Learning / prototyping | Production code |
| < 200 lines | > 200 lines |
| One kernel | Multiple kernels |
| Solo exploration | Team projects |
| Quick experiments | Long-lived codebases |

**Rule of thumb**: Start with a single file. Split when you find yourself scrolling too much or copy-pasting between programs.

## Exercises

1. **Add a new operation**: Implement vector subtraction
   - Add a `__device__` function, kernel, launch function, and verify function
   - Call it from `main.cu` — notice how each layer needs a small addition

2. **Reuse `cuda_utils.h`**: Use it in a new project of your own
   - See how the same utility works across different programs

3. **Add timing**: Use CUDA events (from exercise-02) as a reusable utility
   - Where would you put the timing code in this structure?

4. **Break `vector_ops` further**: What if you had 20 different operations?
   - Consider: `multiply_ops.cu`, `add_ops.cu`, `reduce_ops.cu`

## Comparison: Inline vs Structured

**Inline style (exercises 01-06):**
```cpp
int main() {
    float *h_a = (float*)malloc(bytes);
    checkCudaErrors(cudaMalloc(&d_a, bytes));
    checkCudaErrors(cudaMemcpy(d_a, h_a, bytes, ...));
    kernel<<<blocks, threads>>>(args);
    checkCudaErrors(cudaGetLastError());
    // ... entire program flow in one function
}
```

**Structured style (this exercise):**
```cpp
int main() {
    auto [h_A, h_B, h_C] = allocateHostMemory(n);    // NULL checked
    auto [d_A, d_B, d_C] = allocateDeviceMemory(n);   // Error checked
    copyToDevice(h_A, h_B, d_A, d_B, n);              // Error checked
    launchVectorMultiply(d_A, d_B, d_C, n);            // Launch checked
    // Clean, reusable, each function has a single responsibility
}
```

## Key Takeaways

- **Always check CUDA errors** — the `checkCudaErrors` macro is non-negotiable
- **Separate interface from implementation** — headers declare, `.cu` files define
- **Keep `main()` high-level** — it should read like an outline of your program
- **`__device__` functions** are GPU-side helpers called from kernels
- **Multi-file compilation** speeds up builds and enables code reuse
- **Start simple, refactor when needed** — don't over-engineer from day one

## Congratulations!

You've completed the CUDA Programming Tutorial! You now understand:
- Basic CUDA programming model
- Memory management and optimization
- Thread hierarchy and synchronization
- Real-world GPU-accelerated image processing
- Production code organization and error handling

Continue learning by exploring:
- CUDA libraries: cuBLAS, cuFFT, cuDNN
- Advanced optimizations: warp-level primitives, tensor cores
- Multi-GPU programming
- CUDA + Deep Learning frameworks
