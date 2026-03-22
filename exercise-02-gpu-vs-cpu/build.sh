#!/bin/bash

# Build script for Exercise 02 - GPU vs CPU Performance

set -e

GREEN='\033[0;32m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${GREEN}Building Exercise 02 - GPU vs CPU Performance${NC}"
echo "==============================================="

echo "Cleaning previous build..."
make clean 2>/dev/null || true

echo "Compiling CUDA code..."
if make; then
    echo ""
    echo -e "${GREEN}Build successful!${NC}"
    echo ""
    echo "Run the program with:"
    echo "  ./run.sh"
else
    echo ""
    echo -e "${RED}Build failed!${NC}"
    exit 1
fi
