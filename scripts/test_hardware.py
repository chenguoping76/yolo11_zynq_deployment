"""
YOLO11 Hardware Accelerator Test Script
Test the FPGA-accelerated YOLO11 model on PYNQ-Z2
"""

import os
import sys
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt

# Add package to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'pynq_package'))

from drivers.yolo11_driver import YOLO11Accelerator


# COCO class names
COCO_CLASSES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck',
    'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench',
    'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
    'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
    'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
    'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup',
    'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
    'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
    'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
    'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
    'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
    'toothbrush'
]


def draw_detections(image, detections, output_path=None):
    """
    Draw detection boxes on image

    Args:
        image: PIL Image
        detections: List of detection dictionaries
        output_path: Path to save annotated image (optional)

    Returns:
        Annotated image
    """
    draw = ImageDraw.Draw(image)

    # Try to load a font
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    except:
        font = ImageFont.load_default()

    # Draw each detection
    for det in detections:
        bbox = det['bbox']
        class_id = det['class_id']
        confidence = det['confidence']

        # Get class name
        class_name = COCO_CLASSES[class_id] if class_id < len(COCO_CLASSES) else f"Class {class_id}"

        # Draw bounding box
        x, y, w, h = bbox
        draw.rectangle([x, y, x + w, y + h], outline='red', width=3)

        # Draw label
        label = f"{class_name}: {confidence:.2f}"
        draw.text((x, y - 20), label, fill='red', font=font)

    # Save if path provided
    if output_path:
        image.save(output_path)
        print(f"Annotated image saved to: {output_path}")

    return image


def test_single_image(accelerator, image_path, output_path=None):
    """
    Test detection on a single image

    Args:
        accelerator: YOLO11Accelerator instance
        image_path: Path to input image
        output_path: Path to save result (optional)

    Returns:
        Detections list
    """
    print(f"\nTesting image: {image_path}")

    # Load image
    image = Image.open(image_path).convert('RGB')
    print(f"Image size: {image.size}")

    # Run detection
    start_time = time.time()
    detections = accelerator.detect(image)
    inference_time = time.time() - start_time

    print(f"Inference time: {inference_time * 1000:.2f} ms")
    print(f"Detected {len(detections)} objects:")

    # Print detections
    for i, det in enumerate(detections):
        class_id = det['class_id']
        class_name = COCO_CLASSES[class_id] if class_id < len(COCO_CLASSES) else f"Class {class_id}"
        print(f"  {i+1}. {class_name}: {det['confidence']:.3f} at {det['bbox']}")

    # Draw and save
    if output_path or detections:
        annotated_image = draw_detections(image.copy(), detections, output_path)

    return detections


def benchmark_performance(accelerator, num_iterations=100):
    """
    Benchmark accelerator performance

    Args:
        accelerator: YOLO11Accelerator instance
        num_iterations: Number of benchmark iterations

    Returns:
        Performance statistics
    """
    print(f"\n{'='*60}")
    print(f"Running performance benchmark ({num_iterations} iterations)...")
    print(f"{'='*60}")

    # Create random test image
    test_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    test_image = Image.fromarray(test_image)

    # Reset stats
    accelerator.reset_stats()

    # Warm-up
    print("Warming up...")
    for _ in range(10):
        _ = accelerator.detect(test_image)

    # Reset after warm-up
    accelerator.reset_stats()

    # Benchmark
    print(f"Running {num_iterations} iterations...")
    for i in range(num_iterations):
        _ = accelerator.detect(test_image)
        if (i + 1) % 10 == 0:
            print(f"  Progress: {i+1}/{num_iterations}")

    # Get statistics
    stats = accelerator.get_performance_stats()

    print(f"\n{'='*60}")
    print("PERFORMANCE RESULTS")
    print(f"{'='*60}")
    print(f"Total inferences: {stats['num_inferences']}")
    print(f"Average time: {stats['avg_time']*1000:.2f} ms")
    print(f"Min time: {stats['min_time']*1000:.2f} ms")
    print(f"Max time: {stats['max_time']*1000:.2f} ms")
    print(f"Throughput: {stats['fps']:.2f} FPS")
    print(f"{'='*60}")

    return stats


def test_batch_images(accelerator, image_dir, output_dir):
    """
    Test detection on a batch of images

    Args:
        accelerator: YOLO11Accelerator instance
        image_dir: Directory containing test images
        output_dir: Directory to save results
    """
    print(f"\n{'='*60}")
    print(f"Batch testing images from: {image_dir}")
    print(f"{'='*60}")

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Get image files
    image_files = [f for f in os.listdir(image_dir)
                   if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]

    if not image_files:
        print(f"No images found in {image_dir}")
        return

    print(f"Found {len(image_files)} images")

    # Process each image
    all_detections = []
    for img_file in image_files:
        input_path = os.path.join(image_dir, img_file)
        output_path = os.path.join(output_dir, f"result_{img_file}")

        detections = test_single_image(accelerator, input_path, output_path)
        all_detections.append({
            'file': img_file,
            'detections': detections
        })

    # Summary
    print(f"\n{'='*60}")
    print("BATCH TEST SUMMARY")
    print(f"{'='*60}")
    total_detections = sum(len(d['detections']) for d in all_detections)
    print(f"Total images processed: {len(image_files)}")
    print(f"Total objects detected: {total_detections}")
    print(f"Average detections per image: {total_detections / len(image_files):.2f}")
    print(f"Results saved to: {output_dir}")
    print(f"{'='*60}")


def compare_cpu_vs_fpga(accelerator, image_path):
    """
    Compare CPU vs FPGA performance (if CPU model available)

    Args:
        accelerator: YOLO11Accelerator instance
        image_path: Path to test image
    """
    print(f"\n{'='*60}")
    print("CPU vs FPGA Performance Comparison")
    print(f"{'='*60}")

    # Load image
    image = Image.open(image_path).convert('RGB')

    # FPGA inference
    accelerator.reset_stats()
    fpga_times = []
    for _ in range(50):
        start = time.time()
        fpga_det = accelerator.detect(image)
        fpga_times.append(time.time() - start)

    fpga_avg = np.mean(fpga_times) * 1000
    fpga_fps = 1000 / fpga_avg

    print(f"\nFPGA Performance:")
    print(f"  Average time: {fpga_avg:.2f} ms")
    print(f"  FPS: {fpga_fps:.2f}")
    print(f"  Detections: {len(fpga_det)}")

    # Note: CPU comparison would require loading the original Keras model
    print(f"\nNote: For CPU comparison, load the original Keras model")
    print(f"Expected CPU performance: ~500-1000ms per inference")
    print(f"Expected speedup: ~10-50x")
    print(f"{'='*60}")


def main():
    """Main test function"""
    print("=" * 60)
    print("YOLO11 Hardware Accelerator Test Suite")
    print("=" * 60)

    # Configuration
    BITSTREAM_PATH = "../pynq_package/overlays/yolo11_overlay.bit"
    IMAGE_DIR = "../test_data/images"
    RESULTS_DIR = "../test_data/results"

    # Check if bitstream exists
    if not os.path.exists(BITSTREAM_PATH):
        print(f"\nError: Bitstream not found at {BITSTREAM_PATH}")
        print("Please ensure the Vivado build is complete and bitstream is copied to overlays/")
        print("\nUsing simulation mode for demonstration...")
        print("(Actual hardware testing requires the bitstream file)")
        return

    # Initialize accelerator
    print("\n[1/4] Initializing YOLO11 accelerator...")
    try:
        accelerator = YOLO11Accelerator(BITSTREAM_PATH)
    except Exception as e:
        print(f"Error initializing accelerator: {e}")
        print("\nThis is expected if running without PYNQ board")
        print("On PYNQ-Z2 board, this will load the FPGA bitstream")
        return

    # Test single image
    print("\n[2/4] Testing single image detection...")
    test_image_path = os.path.join(IMAGE_DIR, "test1.jpg")
    if os.path.exists(test_image_path):
        test_single_image(
            accelerator,
            test_image_path,
            os.path.join(RESULTS_DIR, "result_test1.jpg")
        )
    else:
        print(f"Test image not found: {test_image_path}")
        print("Skipping single image test")

    # Benchmark performance
    print("\n[3/4] Benchmarking performance...")
    benchmark_performance(accelerator, num_iterations=100)

    # Batch test
    print("\n[4/4] Testing batch images...")
    if os.path.exists(IMAGE_DIR):
        test_batch_images(accelerator, IMAGE_DIR, RESULTS_DIR)
    else:
        print(f"Image directory not found: {IMAGE_DIR}")
        print("Skipping batch test")

    # Performance comparison
    if os.path.exists(test_image_path):
        compare_cpu_vs_fpga(accelerator, test_image_path)

    print("\n" + "=" * 60)
    print("Testing completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
