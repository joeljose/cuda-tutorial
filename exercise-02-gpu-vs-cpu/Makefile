# Makefile for Exercise 02 - GPU vs CPU Performance Comparison

# CUDA Compiler
NVCC = nvcc

# Compiler flags
ARCH ?= sm_50
NVCCFLAGS = -arch=$(ARCH)

# Target executable
TARGET = gpu_vs_cpu

# Source file
SRC = gpu_vs_cpu.cu

# Default target
all: $(TARGET)

# Build the executable
$(TARGET): $(SRC)
	$(NVCC) $(NVCCFLAGS) $(SRC) -o $(TARGET)

# Run the program
run: $(TARGET)
	./$(TARGET)

# Clean build artifacts
clean:
	rm -f $(TARGET) *.o

.PHONY: all run clean
