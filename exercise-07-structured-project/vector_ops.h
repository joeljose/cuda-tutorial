#ifndef VECTOR_OPS_H
#define VECTOR_OPS_H

#include "cuda_utils.h"
#include <tuple>

// ============================================================================
// Why separate headers?
// ============================================================================
// In real projects, you'll have many kernels across multiple files.
// Declaring functions in headers lets you:
//   1. Reuse them across different programs
//   2. Swap implementations without changing callers
//   3. Test each piece independently
//   4. Keep files small and focused
// ============================================================================

// --- Host-side functions (CPU) ---
// These orchestrate the GPU work: allocate, copy, launch, verify.

std::tuple<float *, float *, float *> allocateHostMemory(int numElements);
std::tuple<float *, float *, float *> allocateDeviceMemory(int numElements);

void copyToDevice(float *h_A, float *h_B, float *d_A, float *d_B, int numElements);
void copyToHost(float *d_C, float *h_C, int numElements);

void launchVectorMultiply(float *d_A, float *d_B, float *d_C, int numElements);
void launchVectorAdd(float *d_A, float *d_B, float *d_C, int numElements);

void verifyMultiply(float *h_A, float *h_B, float *h_C, int numElements);
void verifyAdd(float *h_A, float *h_B, float *h_C, int numElements);

void deallocateMemory(float *h_A, float *h_B, float *h_C,
                      float *d_A, float *d_B, float *d_C);
void cleanUpDevice();

#endif // VECTOR_OPS_H
