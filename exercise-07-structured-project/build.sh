#!/bin/bash
set -e
GREEN='\033[0;32m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${GREEN}Building Exercise 07 - Structured CUDA Project${NC}"
echo "================================================"
make clean 2>/dev/null || true
if make; then
    echo ""
    echo -e "${GREEN}Build successful!${NC}"
    echo "Run with: ./run.sh"
else
    echo -e "${RED}Build failed!${NC}"
    exit 1
fi
