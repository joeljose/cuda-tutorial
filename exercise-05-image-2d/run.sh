#!/bin/bash
set -e
GREEN='\033[0;32m'
RED='\033[0;31m'
NC='\033[0m'

if [ ! -f "./image_2d" ]; then
    echo -e "${RED}Executable not found! Build first: ./build.sh${NC}"
    exit 1
fi

echo -e "${GREEN}Running Exercise 05 - 2D Image Processing${NC}"
echo "==========================================="
./image_2d
echo ""
echo -e "${GREEN}Done! Check output.pgm${NC}"
