# Makefile for Exercise 04 - CUDA Concepts Demo

NVCC = nvcc
NVCCFLAGS = -arch=sm_50
TARGET = concepts_demo
SRC = concepts_demo.cu

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(NVCCFLAGS) $(SRC) -o $(TARGET)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET) *.o

.PHONY: all run clean
