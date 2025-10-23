#!/bin/bash

# YOLO11 Zynq Deployment - Main Build Script
# This script automates the entire deployment pipeline

set -e  # Exit on error

# Color output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Configuration
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="${PROJECT_DIR}/config.yaml"

echo -e "${GREEN}╔════════════════════════════════════════════════════════╗${NC}"
echo -e "${GREEN}║   YOLO11 Zynq-7020 FPGA Deployment Pipeline           ║${NC}"
echo -e "${GREEN}╚════════════════════════════════════════════════════════╝${NC}"
echo ""

# Function to print section header
print_section() {
    echo ""
    echo -e "${YELLOW}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${YELLOW}  $1${NC}"
    echo -e "${YELLOW}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
}

# Function to check command exists
check_command() {
    if ! command -v $1 &> /dev/null; then
        echo -e "${RED}Error: $1 is not installed${NC}"
        exit 1
    fi
}

# Parse arguments
SKIP_QUANTIZATION=false
SKIP_HLS=false
SKIP_VIVADO=false
DEPLOY_ONLY=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --skip-quantization)
            SKIP_QUANTIZATION=true
            shift
            ;;
        --skip-hls)
            SKIP_HLS=true
            shift
            ;;
        --skip-vivado)
            SKIP_VIVADO=true
            shift
            ;;
        --deploy-only)
            DEPLOY_ONLY=true
            shift
            ;;
        --help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --skip-quantization   Skip model quantization step"
            echo "  --skip-hls            Skip HLS synthesis step"
            echo "  --skip-vivado         Skip Vivado build step"
            echo "  --deploy-only         Only deploy to PYNQ (requires bitstream)"
            echo "  --help                Show this help message"
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            exit 1
            ;;
    esac
done

# Step 0: Check dependencies
if [ "$DEPLOY_ONLY" = false ]; then
    print_section "Step 0: Checking Dependencies"

    check_command python3
    check_command pip3

    echo -e "${GREEN}✓ Python3 found${NC}"

    # Check Python packages
    python3 -c "import tensorflow" 2>/dev/null || {
        echo -e "${YELLOW}Warning: TensorFlow not found. Installing...${NC}"
        pip3 install tensorflow
    }

    python3 -c "import keras" 2>/dev/null || {
        echo -e "${YELLOW}Warning: Keras not found. Installing...${NC}"
        pip3 install keras
    }

    echo -e "${GREEN}✓ All dependencies checked${NC}"
fi

# Step 1: Model Quantization
if [ "$SKIP_QUANTIZATION" = false ] && [ "$DEPLOY_ONLY" = false ]; then
    print_section "Step 1: Model Quantization with HGQ2"

    cd "${PROJECT_DIR}/quantization"

    if [ -f "yolo11_quantized.keras" ]; then
        echo -e "${YELLOW}Quantized model already exists. Skipping...${NC}"
        echo -e "${YELLOW}Use --skip-quantization to skip this check${NC}"
    else
        echo "Running quantization (this may take 10-30 minutes)..."
        python3 quantize_model.py

        if [ $? -eq 0 ]; then
            echo -e "${GREEN}✓ Quantization completed successfully${NC}"
        else
            echo -e "${RED}✗ Quantization failed${NC}"
            exit 1
        fi
    fi
else
    echo -e "${YELLOW}Skipping quantization step${NC}"
fi

# Step 2: HLS4ML Conversion
if [ "$SKIP_HLS" = false ] && [ "$DEPLOY_ONLY" = false ]; then
    print_section "Step 2: HLS4ML Conversion and Synthesis"

    cd "${PROJECT_DIR}/scripts"

    if [ -d "${PROJECT_DIR}/hls4ml_output/yolo11_hls" ]; then
        echo -e "${YELLOW}HLS output already exists.${NC}"
        read -p "Regenerate? (y/N): " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            echo "Skipping HLS synthesis..."
        else
            echo "Running HLS4ML conversion (this may take 2-4 hours)..."
            python3 hls4ml_conversion.py

            if [ $? -eq 0 ]; then
                echo -e "${GREEN}✓ HLS synthesis completed successfully${NC}"
            else
                echo -e "${RED}✗ HLS synthesis failed${NC}"
                exit 1
            fi
        fi
    else
        echo "Running HLS4ML conversion (this may take 2-4 hours)..."
        python3 hls4ml_conversion.py

        if [ $? -eq 0 ]; then
            echo -e "${GREEN}✓ HLS synthesis completed successfully${NC}"
        else
            echo -e "${RED}✗ HLS synthesis failed${NC}"
            exit 1
        fi
    fi
else
    echo -e "${YELLOW}Skipping HLS synthesis step${NC}"
fi

# Step 3: Vivado Build
if [ "$SKIP_VIVADO" = false ] && [ "$DEPLOY_ONLY" = false ]; then
    print_section "Step 3: Vivado Synthesis and Implementation"

    check_command vivado

    cd "${PROJECT_DIR}/vivado_project"

    if [ -f "*.bit" ]; then
        echo -e "${YELLOW}Bitstream already exists.${NC}"
        read -p "Rebuild? (y/N): " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            echo "Skipping Vivado build..."
        else
            echo "Running Vivado (this may take 3-6 hours)..."
            vivado -mode batch -source build_vivado.tcl

            if [ $? -eq 0 ]; then
                echo -e "${GREEN}✓ Vivado build completed successfully${NC}"
            else
                echo -e "${RED}✗ Vivado build failed${NC}"
                exit 1
            fi
        fi
    else
        echo "Running Vivado (this may take 3-6 hours)..."
        echo "You can monitor progress in vivado.log"
        vivado -mode batch -source build_vivado.tcl | tee vivado.log

        if [ $? -eq 0 ]; then
            echo -e "${GREEN}✓ Vivado build completed successfully${NC}"
        else
            echo -e "${RED}✗ Vivado build failed${NC}"
            echo "Check vivado.log for details"
            exit 1
        fi
    fi
else
    echo -e "${YELLOW}Skipping Vivado build step${NC}"
fi

# Step 4: Deploy to PYNQ
print_section "Step 4: Deploy to PYNQ Board"

read -p "Enter PYNQ board IP address (default: 192.168.2.99): " PYNQ_IP
PYNQ_IP=${PYNQ_IP:-192.168.2.99}

read -p "Enter PYNQ username (default: xilinx): " PYNQ_USER
PYNQ_USER=${PYNQ_USER:-xilinx}

echo "Testing connection to PYNQ board..."
if ping -c 1 ${PYNQ_IP} &> /dev/null; then
    echo -e "${GREEN}✓ PYNQ board is reachable${NC}"
else
    echo -e "${RED}✗ Cannot reach PYNQ board at ${PYNQ_IP}${NC}"
    echo "Please check:"
    echo "  1. Board is powered on"
    echo "  2. Network cable is connected"
    echo "  3. IP address is correct"
    exit 1
fi

echo "Copying files to PYNQ board..."

# Copy PYNQ package
scp -r "${PROJECT_DIR}/pynq_package" ${PYNQ_USER}@${PYNQ_IP}:/home/xilinx/

# Copy bitstream and hardware files
scp "${PROJECT_DIR}"/vivado_project/*.bit ${PYNQ_USER}@${PYNQ_IP}:/home/xilinx/pynq_package/overlays/ 2>/dev/null || echo "No .bit files found"
scp "${PROJECT_DIR}"/vivado_project/*.hwh ${PYNQ_USER}@${PYNQ_IP}:/home/xilinx/pynq_package/overlays/ 2>/dev/null || echo "No .hwh files found"

# Copy test scripts
scp "${PROJECT_DIR}"/scripts/test_hardware.py ${PYNQ_USER}@${PYNQ_IP}:/home/xilinx/
scp "${PROJECT_DIR}"/scripts/demo.ipynb ${PYNQ_USER}@${PYNQ_IP}:/home/xilinx/

echo "Installing package on PYNQ board..."
ssh ${PYNQ_USER}@${PYNQ_IP} "cd /home/xilinx/pynq_package && sudo pip3 install -e ."

if [ $? -eq 0 ]; then
    echo -e "${GREEN}✓ Deployment completed successfully${NC}"
else
    echo -e "${RED}✗ Deployment failed${NC}"
    exit 1
fi

# Step 5: Test
print_section "Step 5: Quick Test"

read -p "Run quick test on PYNQ board? (Y/n): " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Nn]$ ]]; then
    echo "Running test on PYNQ board..."
    ssh ${PYNQ_USER}@${PYNQ_IP} "cd /home/xilinx && python3 test_hardware.py"
fi

# Summary
print_section "Deployment Summary"

echo -e "${GREEN}All steps completed successfully!${NC}"
echo ""
echo "Next steps:"
echo "  1. SSH to PYNQ: ssh ${PYNQ_USER}@${PYNQ_IP}"
echo "  2. Run tests: python3 test_hardware.py"
echo "  3. Open Jupyter: jupyter notebook --ip=0.0.0.0"
echo "  4. Access notebook: http://${PYNQ_IP}:8888"
echo ""
echo "Documentation:"
echo "  - README.md: Full documentation"
echo "  - docs/QUICKSTART.md: Quick start guide"
echo ""
echo -e "${GREEN}╔════════════════════════════════════════════════════════╗${NC}"
echo -e "${GREEN}║   Deployment Complete! Happy Detecting! 🚀             ║${NC}"
echo -e "${GREEN}╚════════════════════════════════════════════════════════╝${NC}"
