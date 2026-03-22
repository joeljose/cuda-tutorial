# Makefile for Exercise 06 - Image Processing Patterns

NVCC = nvcc
ARCH ?= sm_50
NVCCFLAGS = -arch=$(ARCH)
TARGET = image_patterns
SRC = image_patterns.cu

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(NVCCFLAGS) $(SRC) -o $(TARGET)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET) *.o *.pgm *.png

.PHONY: all run clean
