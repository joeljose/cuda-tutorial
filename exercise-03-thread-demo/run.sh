#!/bin/bash
set -e
GREEN='\033[0;32m'
RED='\033[0;31m'
NC='\033[0m'

if [ ! -f "./thread_demo" ]; then
    echo -e "${RED}Executable not found! Build first: ./build.sh${NC}"
    exit 1
fi

echo -e "${GREEN}Running Exercise 03 - Thread Hierarchy${NC}"
echo "========================================"
./thread_demo
echo ""
echo -e "${GREEN}Done!${NC}"
