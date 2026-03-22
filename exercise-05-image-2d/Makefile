# Makefile for Exercise 05 - 2D Image Processing

NVCC = nvcc
NVCCFLAGS = -arch=sm_50
TARGET = image_2d
SRC = image_2d.cu

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(NVCCFLAGS) $(SRC) -o $(TARGET)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET) *.o *.pgm *.png

.PHONY: all run clean
