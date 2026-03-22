#!/bin/bash
set -e
GREEN='\033[0;32m'
RED='\033[0;31m'
NC='\033[0m'

if [ ! -f "./structured_demo" ]; then
    echo -e "${RED}Executable not found! Build first: ./build.sh${NC}"
    exit 1
fi

echo -e "${GREEN}Running Exercise 07 - Structured CUDA Project${NC}"
echo "================================================"
echo ""
./structured_demo
echo ""
echo -e "${GREEN}Done!${NC}"
