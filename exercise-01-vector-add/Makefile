# Makefile for Exercise 01 - Vector Addition
# CUDA Compiler
NVCC = nvcc

# Compiler flags
# -arch=sm_50 is for older GPUs (Maxwell architecture)
# For newer GPUs, use: -arch=sm_60 (Pascal), sm_70 (Volta), sm_75 (Turing),
#                      sm_80 (Ampere), sm_86 (RTX 30 series), sm_89 (RTX 40 series)
ARCH ?= sm_50
NVCCFLAGS = -arch=$(ARCH)

# Target executable
TARGET = vector_add

# Source file
SRC = vector_add.cu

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

# Phony targets (not actual files)
.PHONY: all run clean
