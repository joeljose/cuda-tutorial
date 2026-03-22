#!/bin/bash

# Build script for Exercise 01 - Vector Addition

set -e

# Colors for output
GREEN='\033[0;32m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${GREEN}Building Exercise 01 - Vector Addition${NC}"
echo "========================================"

# Clean previous build
echo "Cleaning previous build..."
make clean 2>/dev/null || true

# Build
echo "Compiling CUDA code..."
if make; then
    echo ""
    echo -e "${GREEN}Build successful!${NC}"
    echo ""
    echo "Run the program with:"
    echo "  ./run.sh"
    echo ""
    echo "Or directly:"
    echo "  ./vector_add"
else
    echo ""
    echo -e "${RED}Build failed!${NC}"
    exit 1
fi
