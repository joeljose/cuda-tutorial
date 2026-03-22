#!/bin/bash

# Run script for Exercise 02 - GPU vs CPU Performance

set -e

GREEN='\033[0;32m'
RED='\033[0;31m'
NC='\033[0m'

EXECUTABLE="./gpu_vs_cpu"

if [ ! -f "$EXECUTABLE" ]; then
    echo -e "${RED}Executable not found!${NC}"
    echo "Please build first using: ./build.sh"
    exit 1
fi

echo -e "${GREEN}Running Exercise 02 - GPU vs CPU Performance${NC}"
echo "==============================================="
echo ""

$EXECUTABLE

echo ""
echo -e "${GREEN}Program completed successfully!${NC}"
