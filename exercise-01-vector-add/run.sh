#!/bin/bash

# Run script for Exercise 01 - Vector Addition

set -e

# Colors for output
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

EXECUTABLE="./vector_add"

# Check if executable exists
if [ ! -f "$EXECUTABLE" ]; then
    echo -e "${RED}Executable not found!${NC}"
    echo "Please build first using:"
    echo "  ./build.sh"
    exit 1
fi

echo -e "${GREEN}Running Exercise 01 - Vector Addition${NC}"
echo "========================================"
echo ""

# Run the program
$EXECUTABLE

echo ""
echo -e "${GREEN}Program completed successfully!${NC}"
