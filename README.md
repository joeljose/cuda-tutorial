# CUDA Programming Tutorial

A hands-on tutorial for learning CUDA programming through practical exercises. This tutorial covers fundamental to advanced CUDA concepts with working code examples.

## Overview

This tutorial teaches GPU programming with NVIDIA CUDA through 7 progressive exercises. Each exercise includes:
- Complete, runnable CUDA code
- Dedicated Makefile
- Build and run scripts
- Comprehensive README with concepts and experiments

## Prerequisites

- NVIDIA GPU with CUDA support (Compute Capability 5.0+)
- NVIDIA CUDA Toolkit 11.0 or later
- Basic C/C++ programming knowledge
- Linux environment (Ubuntu recommended)
- Docker (optional, for containerized development)

## Tutorial Structure

```
cuda-tutorial/
├── docker-dev/              # Docker development environment
│   ├── Dockerfile           # CUDA 12.2 dev container
│   ├── build_docker.sh      # Build Docker image
│   ├── run_docker.sh        # Run container
│   ├── attach.sh            # Attach to running container
│   └── README.md            # Docker setup guide
│
├── exercise-01-vector-add/  # Introduction to CUDA
├── exercise-02-gpu-vs-cpu/  # Performance comparison
├── exercise-03-thread-demo/ # Thread hierarchy
├── exercise-04-concepts-demo/ # Advanced concepts
├── exercise-05-image-2d/    # 2D image processing
├── exercise-06-image-patterns/ # Advanced patterns
└── exercise-07-structured-project/ # Production code structure
```

## Exercises

### [Exercise 01: Vector Addition](exercise-01-vector-add/)
**Concepts**: Basic CUDA programming, kernel launch, memory management

Learn the fundamentals:
- Writing CUDA kernels with `__global__`
- Allocating GPU memory with `cudaMalloc`
- Transferring data with `cudaMemcpy`
- Launching kernels with `<<<blocks, threads>>>`
- Thread indexing and bounds checking

### [Exercise 02: GPU vs CPU Performance](exercise-02-gpu-vs-cpu/)
**Concepts**: Performance measurement, GPU overhead, speedup analysis

Understand when GPU acceleration helps:
- Measuring CPU vs GPU execution time
- Memory transfer overhead
- Speedup calculation
- Problem size effects on performance

### [Exercise 03: Thread Hierarchy](exercise-03-thread-demo/)
**Concepts**: Threads, blocks, grids, multi-dimensional indexing

Master CUDA's execution model:
- 3-level thread hierarchy (grid → blocks → threads)
- Built-in variables: `threadIdx`, `blockIdx`, `blockDim`, `gridDim`
- 1D, 2D, and 3D thread configurations
- Mapping threads to data

### [Exercise 04: CUDA Concepts](exercise-04-concepts-demo/)
**Concepts**: Memory hierarchy, shared memory, synchronization, warps

Deep dive into advanced features:
- Memory types: registers, shared, global, constant
- Shared memory for inter-thread communication
- `__syncthreads()` barrier synchronization
- Warp execution model (32 threads)
- Atomic operations
- Memory coalescing

### [Exercise 05: 2D Image Processing](exercise-05-image-2d/)
**Concepts**: 2D thread indexing, image operations, boundary handling

Apply CUDA to real-world image processing:
- 2D block and grid configuration
- Processing pixels in parallel
- Reading/writing PGM images
- Boundary checking
- Common image operations

### [Exercise 06: Image Processing Patterns](exercise-06-image-patterns/)
**Concepts**: Convolution, filters, shared memory optimization

Advanced image processing techniques:
- Convolution kernels (blur, edges, sharpen)
- Tile-based processing with shared memory
- Border handling strategies
- Separable convolutions
- Multi-pass processing
- Performance optimization

### [Exercise 07: Structured CUDA Project](exercise-07-structured-project/)
**Concepts**: Project organization, error handling, multi-file compilation

Organize CUDA code for production:
- Splitting code across multiple files (headers, kernels, main)
- Reusable error checking macros (`checkCudaErrors`)
- Kernel launch error checking (`cudaGetLastError`)
- `__device__` helper functions
- Multi-file `nvcc` compilation and linking

## Quick Start

### Option 1: Docker Environment (Recommended)

Provides a complete CUDA development environment with all dependencies:

```bash
# Build Docker image
cd docker-dev
./build_docker.sh

# Run container (mounts tutorial directory)
./run_docker.sh

# Inside container, run any exercise
cd exercise-01-vector-add
./build.sh
./run.sh
```

See [docker-dev/README.md](docker-dev/README.md) for detailed Docker setup.

### Option 2: Direct Installation

If you have CUDA toolkit installed on your system:

```bash
# Navigate to any exercise
cd exercise-01-vector-add

# Build
./build.sh

# Run
./run.sh
```

## Building and Running Exercises

Each exercise follows the same structure:

```bash
cd exercise-XX-name/

# Build the executable
./build.sh

# Run the program
./run.sh

# Clean build artifacts
make clean
```

## Learning Path

**Recommended order**:
1. Start with Exercise 01 (basics)
2. Progress sequentially through Exercise 07
3. Experiment with modifications in each exercise
4. Try the suggested experiments in each README

**Time estimate**: 1-2 hours per exercise for learning and experimentation

## GPU Requirements

### Minimum

- Compute Capability 5.0 (Maxwell architecture)
- Examples: GTX 750 Ti, GTX 960, Tesla M40

### Recommended

- Compute Capability 7.0+ (Volta or newer)
- Examples: RTX 2060+, RTX 3060+, Tesla V100, A100

### Check Your GPU

```bash
# Check GPU compute capability
nvidia-smi

# Or use the deviceQuery sample from CUDA toolkit
```

## Modifying for Your GPU

Each Makefile specifies compute capability:

```makefile
ARCH ?= sm_50
NVCCFLAGS = -arch=$(ARCH)
```

Override on the command line:
```bash
make ARCH=sm_89  # For your specific GPU
```

Common architectures:
- **sm_50**: Maxwell (GTX 750, GTX 9xx)
- **sm_60**: Pascal (GTX 10xx, Tesla P100)
- **sm_70**: Volta (Tesla V100)
- **sm_75**: Turing (RTX 20xx, GTX 16xx)
- **sm_80**: Ampere (A100, RTX 30xx)
- **sm_86**: Ampere (RTX 3090, A6000)
- **sm_89**: Ada Lovelace (RTX 40xx)

## Troubleshooting

### "nvcc: command not found"

Install CUDA Toolkit or use Docker environment.

### "no CUDA-capable device is detected"

Ensure:
1. NVIDIA GPU is installed
2. NVIDIA drivers are installed (`nvidia-smi` works)
3. GPU has CUDA support

### Compilation Errors

Check that `-arch=sm_XX` matches your GPU's compute capability.

### Permission Denied on Scripts

```bash
chmod +x build.sh run.sh
```

### Out of Memory Errors

Reduce problem size in the code (edit the `.cu` file).

## Additional Resources

### Official Documentation
- [CUDA C Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [CUDA C Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- [CUDA Toolkit Documentation](https://docs.nvidia.com/cuda/)

### Learning Resources
- [NVIDIA CUDA Training](https://www.nvidia.com/en-us/training/)
- [Udacity: Intro to Parallel Programming](https://www.udacity.com/course/intro-to-parallel-programming--cs344)
- [CUDA by Example](http://www.cudabyexample.com/)

### Tools
- **nvprof / Nsight Systems**: Profiling tools
- **Nsight Compute**: Kernel analysis
- **cuda-memcheck**: Memory error detection
- **nvcc**: CUDA compiler

## Contributing

Found an issue or have improvements? Feel free to:
1. Report bugs
2. Suggest new exercises
3. Improve documentation
4. Share your modifications

## License

This tutorial is provided for educational purposes. Feel free to use and modify for learning.

## Acknowledgments

This tutorial covers fundamental CUDA concepts using best practices from NVIDIA documentation and community resources.

---

**Happy GPU Programming!** 🚀

Start with [Exercise 01: Vector Addition](exercise-01-vector-add/) to begin your CUDA journey.
