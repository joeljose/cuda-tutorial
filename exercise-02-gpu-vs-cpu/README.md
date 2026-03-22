# Exercise 02: GPU vs CPU Performance Comparison

## Objective

Compare the performance of GPU and CPU implementations of the same vector addition operation to understand when GPU acceleration is beneficial.

## What You'll Learn

- Measuring execution time for both CPU and GPU
- Understanding the overhead of GPU memory transfers
- When GPU acceleration provides actual speedup
- The importance of problem size in GPU performance
- Using CUDA events for precise timing

## Concepts Covered

### Performance Comparison

This exercise runs the same vector addition operation on both CPU and GPU, measuring:
- **CPU execution time**: Sequential processing
- **GPU computation time**: Parallel processing only
- **GPU total time**: Including memory transfers
- **Speedup factor**: GPU vs CPU performance ratio

### Memory Transfer Overhead

GPU operations include overhead from:
1. **Host to Device**: Copying input data to GPU
2. **Computation**: Actual parallel processing
3. **Device to Host**: Copying results back to CPU

For small datasets, this overhead can make GPU slower than CPU!

### When is GPU Faster?

GPU acceleration is beneficial when:
- **Large datasets**: Overhead amortized over many operations
- **Parallel workload**: Operations can run independently
- **Compute-intensive**: More computation than data transfer
- **Repeated operations**: Data stays on GPU between operations

## Building and Running

### Build

```bash
./build.sh
```

### Run

```bash
./run.sh
```

### Clean

```bash
make clean
```

## Expected Output

```
Vector size: 10000000 elements
Array size: 38.1 MB

Initializing arrays...

--- CPU Execution ---
CPU computation time: XXX.XX ms

--- GPU Execution ---
Copying data to GPU...
Launching kernel...
GPU computation time: X.XX ms
Copying results back...
GPU total time (with transfers): XX.XX ms

Verifying results...
SUCCESS! All results match.

Performance Summary:
  CPU time:     XXX.XX ms
  GPU time:     X.XX ms (computation only)
  GPU total:    XX.XX ms (with transfers)
  Speedup:      XX.Xx (computation only)
  Speedup:      X.Xx (including transfers)
```

## Analysis Questions

1. **Why is GPU computation faster?**
   - Thousands of threads working in parallel
   - Specialized hardware for arithmetic operations

2. **Why does including transfers reduce speedup?**
   - PCIe bus has limited bandwidth
   - Memory copying is sequential operation

3. **What if array size were smaller?**
   - Try changing `n` to 1,000 or 10,000
   - GPU might be slower due to overhead!

4. **How to maximize GPU benefit?**
   - Keep data on GPU across multiple operations
   - Minimize host-device transfers
   - Use larger datasets

## Experiments to Try

1. **Vary problem size**:
   ```cpp
   int n = 1000;      // Very small - CPU likely faster
   int n = 100000;    // Medium - GPU starts to win
   int n = 100000000; // Large - GPU dominates
   ```

2. **Add more complex operations**:
   - Change kernel to do more computation
   - See how speedup increases with compute intensity

3. **Measure transfer time separately**:
   - Add timing around `cudaMemcpy` calls
   - Calculate percentage of time spent on transfers

4. **Optimize memory usage**:
   - Try `cudaMallocHost` for pinned memory
   - Measure if it improves transfer speed

## Key Takeaways

- **GPU is not always faster**: Small datasets have overhead
- **Measure everything**: Computation vs total time
- **Problem size matters**: Larger problems favor GPU
- **Minimize transfers**: Keep data on GPU when possible
- **Understand your workload**: Parallel and compute-intensive work benefits most

## Next Steps

Move to [Exercise 03: Thread Hierarchy](../exercise-03-thread-demo/) to learn about CUDA's thread organization and how to effectively map problems to the GPU architecture.
