# Exercise 04: CUDA Concepts Demo

## Objective

Explore advanced CUDA concepts including memory hierarchy, shared memory, synchronization, and warp execution.

## What You'll Learn

- CUDA memory hierarchy (global, shared, local, registers)
- Using shared memory for inter-thread communication
- Thread synchronization with `__syncthreads()`
- Warp execution model (32 threads execute together)
- Memory coalescing and bank conflicts
- Atomic operations for thread-safe updates

## Concepts Covered

### Memory Hierarchy

From fastest to slowest:

1. **Registers**: Per-thread, fastest
2. **Shared Memory**: Per-block, programmable cache
3. **Global Memory**: Accessible by all threads, slowest
4. **Constant Memory**: Read-only, cached
5. **Texture Memory**: Optimized for 2D spatial locality

### Shared Memory

```cpp
__shared__ float sharedData[256];  // Shared within block

// Each thread writes to shared memory
sharedData[threadIdx.x] = data;

// Synchronize before reading
__syncthreads();

// Now all threads can read updated values
float value = sharedData[otherThreadId];
```

### Synchronization

- **`__syncthreads()`**: Barrier - all threads in block must reach this point
- **Atomic operations**: `atomicAdd()`, `atomicMax()`, etc. for race-free updates
- **No global synchronization**: Can't sync across blocks (except kernel boundaries)

### Warp Execution

- GPU executes threads in groups of 32 (warps)
- All threads in a warp execute the same instruction (SIMT)
- Divergent branches (if/else) can reduce performance
- Memory accesses are most efficient when coalesced

## Building and Running

```bash
./build.sh
./run.sh
```

## Expected Output

Demonstrations of:
- Shared memory usage and speedup
- Synchronization patterns
- Memory coalescing effects
- Atomic operations

## Common Pitfalls

1. **Forgetting `__syncthreads()`**:
   - Race conditions in shared memory
   - Undefined behavior

2. **Shared memory bank conflicts**:
   - Occurs when multiple threads access same bank
   - Solution: Pad arrays or reorganize access pattern

3. **Divergent warps**:
   - Different threads taking different branches
   - Reduces parallelism within warp

4. **Uncoalesced memory access**:
   - Non-contiguous global memory reads/writes
   - Drastically reduces bandwidth

## Optimization Techniques

1. **Use shared memory**:
   - Stage data from global memory
   - Reduce global memory accesses

2. **Coalesce memory accesses**:
   - Adjacent threads access adjacent memory locations
   - Maximize memory bandwidth

3. **Minimize divergence**:
   - Reorganize conditionals
   - Use warp-level primitives

4. **Optimize occupancy**:
   - Balance threads per block with register/shared memory usage
   - Use `nvprof` or `nsys` to profile

## Next Steps

[Exercise 05: 2D Image Processing](../exercise-05-image-2d/) - Apply these concepts to real-world image processing on 2D data.
