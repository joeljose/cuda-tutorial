#!/bin/bash
set -e
GREEN='\033[0;32m'
RED='\033[0;31m'
NC='\033[0m'

if [ ! -f "./image_patterns" ]; then
    echo -e "${RED}Executable not found! Build first: ./build.sh${NC}"
    exit 1
fi

echo -e "${GREEN}Running Exercise 06 - Image Patterns${NC}"
echo "======================================"
./image_patterns
echo ""
echo -e "${GREEN}Done! Check generated .pgm files${NC}"
