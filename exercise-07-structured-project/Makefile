# Makefile for Exercise 07 - Structured CUDA Project
#
# This Makefile demonstrates multi-file CUDA compilation.
# Unlike exercises 01-06 (single .cu file), this builds
# separate object files and links them together.

NVCC = nvcc
ARCH ?= sm_50
NVCCFLAGS = -arch=$(ARCH) -std=c++17

TARGET = structured_demo

# Source files — in bigger projects this list grows
SRCS = main.cu vector_ops.cu
OBJS = $(SRCS:.cu=.o)
HEADERS = cuda_utils.h vector_ops.h

all: $(TARGET)

# Link object files into final executable
$(TARGET): $(OBJS)
	$(NVCC) $(NVCCFLAGS) $(OBJS) -o $(TARGET)

# Compile each .cu into a .o (recompiles if headers change)
%.o: %.cu $(HEADERS)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET) $(OBJS)

.PHONY: all run clean
