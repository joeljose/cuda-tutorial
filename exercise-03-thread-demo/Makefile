# Makefile for Exercise 03 - Thread Hierarchy Demo

NVCC = nvcc
NVCCFLAGS = -arch=sm_50
TARGET = thread_demo
SRC = thread_demo.cu

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(NVCCFLAGS) $(SRC) -o $(TARGET)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET) *.o

.PHONY: all run clean
