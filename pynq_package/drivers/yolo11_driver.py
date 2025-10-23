"""
YOLO11 Hardware Accelerator Driver for PYNQ
Provides Python interface to FPGA-accelerated YOLO11 inference
"""

import numpy as np
from pynq import Overlay, allocate
from pynq import MMIO
import time


class YOLO11Accelerator:
    """
    YOLO11 Hardware Accelerator Driver

    This class provides a high-level interface to the FPGA-accelerated
    YOLO11 object detection model on Zynq-7020.
    """

    def __init__(self, bitstream_path, dtbo_path=None):
        """
        Initialize YOLO11 accelerator

        Args:
            bitstream_path: Path to .bit file
            dtbo_path: Path to device tree overlay (optional)
        """
        print("Initializing YOLO11 Hardware Accelerator...")

        # Load overlay
        self.overlay = Overlay(bitstream_path, dtbo=dtbo_path)
        print(f"Overlay loaded from: {bitstream_path}")

        # Get DMA engine
        self.dma = self.overlay.axi_dma_0

        # Get YOLO accelerator IP (adjust name based on your design)
        try:
            self.yolo_ip = self.overlay.yolo11_accel_0
            print("YOLO11 IP core found")
        except AttributeError:
            print("Warning: YOLO11 IP core not found in overlay")
            self.yolo_ip = None

        # Configuration
        self.input_shape = (224, 224, 3)
        self.num_classes = 80
        self.confidence_threshold = 0.5
        self.iou_threshold = 0.45

        # Performance metrics
        self.inference_times = []

        print("YOLO11 Accelerator initialized successfully")

    def preprocess_image(self, image):
        """
        Preprocess input image for FPGA inference

        Args:
            image: Input image (numpy array or PIL Image)

        Returns:
            Preprocessed image array
        """
        from PIL import Image

        # Convert to PIL if needed
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image.astype('uint8'))

        # Resize to input shape
        image = image.resize(self.input_shape[:2])

        # Convert to array
        img_array = np.array(image, dtype=np.float32)

        # Normalize to [0, 1]
        img_array = img_array / 255.0

        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)

        return img_array

    def allocate_buffers(self):
        """
        Allocate DMA buffers for input and output

        Returns:
            input_buffer, output_buffer
        """
        # Input buffer
        input_size = int(np.prod(self.input_shape))
        input_buffer = allocate(shape=(input_size,), dtype=np.float32)

        # Output buffer (approximate size for YOLO output)
        # Format: [num_detections, (x, y, w, h, conf, class_probs...)]
        output_size = 2100 * (4 + 1 + self.num_classes)  # Approximate
        output_buffer = allocate(shape=(output_size,), dtype=np.float32)

        return input_buffer, output_buffer

    def inference(self, image, use_dma=True):
        """
        Run inference on FPGA

        Args:
            image: Input image (numpy array or PIL Image)
            use_dma: Use DMA for data transfer (default: True)

        Returns:
            Raw model output
        """
        start_time = time.time()

        # Preprocess image
        img_preprocessed = self.preprocess_image(image)

        # Flatten for DMA transfer
        img_flat = img_preprocessed.flatten()

        if use_dma and self.dma is not None:
            # Allocate buffers
            input_buffer, output_buffer = self.allocate_buffers()

            # Copy data to input buffer
            np.copyto(input_buffer, img_flat[:len(input_buffer)])

            # DMA transfer
            self.dma.sendchannel.transfer(input_buffer)
            self.dma.recvchannel.transfer(output_buffer)

            # Wait for completion
            self.dma.sendchannel.wait()
            self.dma.recvchannel.wait()

            # Get results
            output = np.array(output_buffer)

            # Free buffers
            del input_buffer
            del output_buffer

        else:
            # Fallback: direct memory-mapped IO (if available)
            if self.yolo_ip is not None:
                output = self._mmio_inference(img_flat)
            else:
                raise RuntimeError("No inference method available")

        # Record inference time
        inference_time = time.time() - start_time
        self.inference_times.append(inference_time)

        return output

    def _mmio_inference(self, img_flat):
        """
        Inference using memory-mapped IO (fallback method)

        Args:
            img_flat: Flattened input image

        Returns:
            Model output
        """
        # This is a placeholder - actual implementation depends on IP design
        # You would need to write to input registers and read from output registers
        print("Warning: Using MMIO inference (not yet implemented)")
        return np.zeros((2100, 4 + self.num_classes))

    def postprocess_output(self, raw_output):
        """
        Postprocess FPGA output to detection boxes

        Args:
            raw_output: Raw model output from FPGA

        Returns:
            List of detections: [(x, y, w, h, confidence, class_id), ...]
        """
        detections = []

        # Reshape output (depends on your model design)
        # This is a simplified version
        try:
            num_predictions = len(raw_output) // (4 + self.num_classes)
            output_reshaped = raw_output.reshape(num_predictions, -1)

            for pred in output_reshaped:
                # Extract box coordinates
                x, y, w, h = pred[:4]

                # Extract confidence and class scores
                class_scores = pred[4:]
                class_id = np.argmax(class_scores)
                confidence = class_scores[class_id]

                # Filter by confidence threshold
                if confidence > self.confidence_threshold:
                    detections.append({
                        'bbox': [float(x), float(y), float(w), float(h)],
                        'confidence': float(confidence),
                        'class_id': int(class_id)
                    })

        except Exception as e:
            print(f"Error in postprocessing: {e}")

        # Apply NMS
        detections = self._non_max_suppression(detections)

        return detections

    def _non_max_suppression(self, detections):
        """
        Apply Non-Maximum Suppression

        Args:
            detections: List of detection dictionaries

        Returns:
            Filtered detections
        """
        if len(detections) == 0:
            return []

        # Sort by confidence
        detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)

        # NMS algorithm
        keep = []
        while len(detections) > 0:
            keep.append(detections[0])
            detections = [
                det for det in detections[1:]
                if self._calculate_iou(keep[-1]['bbox'], det['bbox']) < self.iou_threshold
            ]

        return keep

    def _calculate_iou(self, box1, box2):
        """
        Calculate Intersection over Union

        Args:
            box1, box2: Boxes in format [x, y, w, h]

        Returns:
            IoU value
        """
        x1, y1, w1, h1 = box1
        x2, y2, w2, h2 = box2

        # Calculate intersection
        xi1 = max(x1, x2)
        yi1 = max(y1, y2)
        xi2 = min(x1 + w1, x2 + w2)
        yi2 = min(y1 + h1, y2 + h2)

        inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)

        # Calculate union
        box1_area = w1 * h1
        box2_area = w2 * h2
        union_area = box1_area + box2_area - inter_area

        # Calculate IoU
        iou = inter_area / union_area if union_area > 0 else 0

        return iou

    def detect(self, image):
        """
        High-level detection API

        Args:
            image: Input image (numpy array or PIL Image)

        Returns:
            List of detections with bounding boxes and classes
        """
        # Run inference
        raw_output = self.inference(image)

        # Postprocess
        detections = self.postprocess_output(raw_output)

        return detections

    def get_performance_stats(self):
        """
        Get performance statistics

        Returns:
            Dictionary with performance metrics
        """
        if len(self.inference_times) == 0:
            return None

        return {
            'num_inferences': len(self.inference_times),
            'avg_time': np.mean(self.inference_times),
            'min_time': np.min(self.inference_times),
            'max_time': np.max(self.inference_times),
            'fps': 1.0 / np.mean(self.inference_times)
        }

    def reset_stats(self):
        """Reset performance statistics"""
        self.inference_times = []

    def __del__(self):
        """Cleanup resources"""
        if hasattr(self, 'overlay'):
            self.overlay.free()


class YOLO11Overlay(Overlay):
    """
    Custom Overlay class for YOLO11 accelerator
    Provides easy access to hardware components
    """

    def __init__(self, bitstream_path, dtbo_path=None, download=True):
        """Initialize YOLO11 overlay"""
        super().__init__(bitstream_path, dtbo=dtbo_path, download=download)

        # Initialize accelerator driver
        self.yolo_accel = YOLO11Accelerator(bitstream_path, dtbo_path)

    def detect(self, image):
        """Wrapper for detection"""
        return self.yolo_accel.detect(image)

    def get_stats(self):
        """Get performance stats"""
        return self.yolo_accel.get_performance_stats()
