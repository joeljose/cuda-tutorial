#include "vector_ops.h"

// ============================================================================
// Exercise 07: Structured CUDA Project
// ============================================================================
//
// This exercise demonstrates how to organize a CUDA project for production:
//
//   cuda_utils.h    — Error checking macros, GPU info (reusable across projects)
//   vector_ops.h    — Function declarations (the "interface")
//   vector_ops.cu   — Kernels + host functions (the "implementation")
//   main.cu         — Program entry point (the "orchestrator")
//
// Notice how main() reads like plain English — each step is one function call.
// Compare this to exercises 01-06 where everything was in one main().
//
// Both styles are valid! Use inline style for small programs/prototypes,
// and this structured style when your project grows beyond ~200 lines.
// ============================================================================

int main(void)
{
    int numElements = 500000;

    printf("========================================\n");
    printf("  Structured CUDA Project Demo\n");
    printf("  %d elements per vector\n", numElements);
    printf("========================================\n\n");

    // --- Step 0: Show GPU info ---
    printf("[GPU Info]\n");
    printGPUInfo();

    // --- Step 1: Allocate memory ---
    printf("\n[Allocating Memory]\n");
    auto [h_A, h_B, h_C] = allocateHostMemory(numElements);
    auto [d_A, d_B, d_C] = allocateDeviceMemory(numElements);

    // --- Step 2: Copy data to GPU ---
    printf("\n[Copying to Device]\n");
    copyToDevice(h_A, h_B, d_A, d_B, numElements);

    // --- Step 3: Run vector multiplication ---
    printf("\n[Vector Multiplication: C = A * B]\n");
    launchVectorMultiply(d_A, d_B, d_C, numElements);
    copyToHost(d_C, h_C, numElements);
    verifyMultiply(h_A, h_B, h_C, numElements);

    // --- Step 4: Reuse same buffers for addition ---
    // This shows how structured code enables easy reuse.
    // Same allocations, same copy — just a different kernel.
    printf("\n[Vector Addition: C = A + B]\n");
    launchVectorAdd(d_A, d_B, d_C, numElements);
    copyToHost(d_C, h_C, numElements);
    verifyAdd(h_A, h_B, h_C, numElements);

    // --- Step 5: Cleanup ---
    printf("\n[Cleanup]\n");
    deallocateMemory(h_A, h_B, h_C, d_A, d_B, d_C);
    cleanUpDevice();

    printf("\n========================================\n");
    printf("  All operations completed successfully!\n");
    printf("========================================\n");

    return 0;
}
