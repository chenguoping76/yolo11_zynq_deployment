# Quick Start Guide

## YOLO11 on PYNQ-Z2 in 5 Steps

This guide will help you deploy YOLO11 on your PYNQ-Z2 board in under 30 minutes (excluding Vivado synthesis time).

## Prerequisites Checklist

- [ ] PYNQ-Z2 board with PYNQ 3.0+ image
- [ ] Host PC with Ubuntu 18.04+ and Vivado 2020.1+
- [ ] Python 3.8+ with pip
- [ ] Network connection to PYNQ board
- [ ] 16GB+ SD card
- [ ] Test images for object detection

## Step-by-Step Instructions

### 1. Setup Development Environment (5 min)

```bash
# Install Python dependencies
pip install tensorflow keras hgq hls4ml numpy opencv-python pillow

# Clone project (or use existing files)
cd yolo11_zynq_deployment
```

### 2. Model Quantization (10-30 min)

```bash
# Run quantization script
cd quantization
python quantize_model.py

# Wait for training to complete
# Output: yolo11_quantized.keras
```

**Note**: This uses a dummy dataset. For production, use COCO dataset.

### 3. HLS Synthesis (2-4 hours)

```bash
# Convert to HLS and synthesize
cd ../scripts
python hls4ml_conversion.py

# This will take 2-4 hours depending on your PC
# Go get coffee ☕
```

### 4. Vivado Build (3-6 hours)

```bash
# Build FPGA bitstream
cd ../vivado_project
vivado -mode batch -source build_vivado.tcl

# Alternative: Use GUI for debugging
# vivado -mode gui
```

**Parallel Option**: Steps 3 and 4 can be optimized by reviewing HLS config first.

### 5. Deploy to PYNQ (5 min)

```bash
# Copy files to PYNQ board (adjust IP as needed)
PYNQ_IP=192.168.2.99

scp -r pynq_package xilinx@${PYNQ_IP}:/home/xilinx/
scp vivado_project/*.bit xilinx@${PYNQ_IP}:/home/xilinx/pynq_package/overlays/
scp vivado_project/*.hwh xilinx@${PYNQ_IP}:/home/xilinx/pynq_package/overlays/

# SSH to PYNQ
ssh xilinx@${PYNQ_IP}

# Install package on PYNQ
cd /home/xilinx/pynq_package
sudo pip3 install -e .
```

## First Test

### Option A: Python Script

```python
from yolo11_pynq import YOLO11Accelerator
from PIL import Image

# Load accelerator
accel = YOLO11Accelerator('/home/xilinx/pynq_package/overlays/yolo11_overlay.bit')

# Test image
img = Image.open('/home/xilinx/test.jpg')

# Detect objects
detections = accel.detect(img)

# Print results
print(f"Found {len(detections)} objects")
for det in detections:
    print(f"  - Class {det['class_id']}: {det['confidence']:.2f}")

# Get performance stats
stats = accel.get_performance_stats()
print(f"Average inference: {stats['avg_time']*1000:.2f} ms")
print(f"FPS: {stats['fps']:.2f}")
```

### Option B: Jupyter Notebook

```bash
# On PYNQ board
jupyter notebook --ip=0.0.0.0 --no-browser

# Access from browser: http://192.168.2.99:8888
# Open: scripts/demo.ipynb
```

## Quick Benchmark

Run the test script:

```bash
cd /home/xilinx
python3 scripts/test_hardware.py
```

Expected output:
```
PERFORMANCE RESULTS
============================================================
Total inferences: 100
Average time: 25.32 ms
Min time: 23.45 ms
Max time: 28.76 ms
Throughput: 39.49 FPS
============================================================
```

## Troubleshooting Quick Fixes

### Issue: "Bitstream not found"
```bash
# Check file exists
ls -l /home/xilinx/pynq_package/overlays/*.bit

# Verify permissions
chmod 644 /home/xilinx/pynq_package/overlays/*.bit
```

### Issue: "PYNQ board not accessible"
```bash
# Find PYNQ IP
# On PYNQ, run: hostname -I

# Test connection
ping 192.168.2.99

# Reset if needed
# Press reset button on PYNQ board
```

### Issue: "Out of memory during synthesis"
```yaml
# Edit config.yaml
model:
  input_shape: [160, 160, 3]  # Reduce from 224

hls4ml:
  reuse_factor: 16  # Increase from 8
```

### Issue: "Low detection accuracy"
```yaml
# Edit config.yaml
quantization:
  weight_bits: 16  # Increase from 8
  activation_bits: 16
  epochs: 100  # Increase training
```

## Performance Optimization Tips

### Tip 1: Faster Inference
- Enable DMA: Already configured in driver
- Batch processing: Process multiple images
- Pipeline: Use async processing

### Tip 2: Better Accuracy
- Longer QAT: Increase training epochs
- Higher precision: Use 16-bit quantization
- Better calibration: Use real dataset

### Tip 3: Resource Optimization
- Increase reuse factor (slower but smaller)
- Reduce input resolution
- Simplify model architecture

## Next Steps

1. **Test with real images**: Copy your images to test_data/images/
2. **Benchmark**: Run full benchmark suite
3. **Optimize**: Tune configuration for your use case
4. **Deploy**: Integrate into your application

## Common Use Cases

### Use Case 1: Real-time Surveillance
```python
# Process video stream
import cv2

cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    detections = accel.detect(Image.fromarray(frame))
    # Draw and display...
```

### Use Case 2: Batch Processing
```python
# Process folder of images
import os
from pathlib import Path

image_dir = Path('/home/xilinx/images')
for img_path in image_dir.glob('*.jpg'):
    img = Image.open(img_path)
    detections = accel.detect(img)
    # Save results...
```

### Use Case 3: Edge AI Application
```python
# Integrate with IoT
import paho.mqtt.client as mqtt

def on_detection(detections):
    # Send to cloud
    client.publish('iot/detections', json.dumps(detections))

# Process and send
detections = accel.detect(img)
on_detection(detections)
```

## Getting Help

- **Documentation**: See README.md for full details
- **Examples**: Check scripts/ folder for more examples
- **Issues**: Report bugs on GitHub
- **Community**: Join PYNQ community forum

## Estimated Time Breakdown

| Task | Time | Can Skip? |
|------|------|-----------|
| Environment Setup | 5 min | No |
| Quantization | 10-30 min | No |
| HLS Synthesis | 2-4 hours | No |
| Vivado Build | 3-6 hours | No |
| Deploy to PYNQ | 5 min | No |
| Testing | 10 min | Yes |
| **Total** | **6-11 hours** | - |

**Note**: Most time is automated synthesis. Actual hands-on time is ~30 minutes.

## Success Checklist

- [x] Environment set up
- [x] Model quantized
- [x] HLS synthesis completed
- [x] Bitstream generated
- [x] Package deployed to PYNQ
- [x] First detection successful
- [x] Performance benchmarked

Congratulations! You've successfully deployed YOLO11 on FPGA! 🎉

---

For detailed information, see the main [README.md](README.md).
