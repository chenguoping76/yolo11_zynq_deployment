"""
YOLO11 Model Quantization using HGQ2
Quantization-Aware Training for FPGA deployment
"""

import os
import yaml
import numpy as np
import keras
from keras import optimizers, callbacks
import hgq
from hgq.layers import HQuantize, HDenseQuantize, HConv2DQuantize
from models.yolo11_model import create_yolo11


def load_config(config_path='config.yaml'):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def convert_to_quantized_model(model, config):
    """
    Convert Keras model to quantized model using HGQ2

    Args:
        model: Original Keras model
        config: Quantization configuration

    Returns:
        Quantized model
    """
    quant_config = config['quantization']

    # Create HGQ configuration
    hgq_config = hgq.HGQConfig(
        weight_quantizer=hgq.quantizers.UniformQuantizer(
            bits=quant_config['weight_bits'],
            symmetric=True,
            alpha='auto'
        ),
        activation_quantizer=hgq.quantizers.UniformQuantizer(
            bits=quant_config['activation_bits'],
            symmetric=False,
            alpha='auto'
        ),
        input_quantizer=hgq.quantizers.UniformQuantizer(
            bits=quant_config['input_bits'],
            symmetric=False,
            alpha='auto'
        ),
        output_quantizer=hgq.quantizers.UniformQuantizer(
            bits=quant_config['output_bits'],
            symmetric=False,
            alpha='auto'
        ),
        bias_quantizer=hgq.quantizers.UniformQuantizer(
            bits=quant_config['weight_bits'] + quant_config['activation_bits'],
            symmetric=True,
            alpha='auto'
        ) if quant_config['use_bias_quantization'] else None,
    )

    # Apply quantization to model
    quantized_model = hgq.quantize_model(
        model,
        config=hgq_config,
        aggressive=True  # More aggressive quantization for FPGA
    )

    return quantized_model


def create_dummy_dataset(input_shape, num_classes, num_samples=1000):
    """
    Create dummy dataset for demonstration
    In practice, replace with real COCO dataset
    """
    # Input images
    X = np.random.randn(num_samples, *input_shape).astype(np.float32)

    # Dummy labels (for demonstration)
    # In real scenario, use proper YOLO format labels
    num_predictions = 2100  # Approximate for 224x224 input
    y = np.random.randn(num_samples, num_predictions, num_classes + 4).astype(np.float32)

    return X, y


def quantization_aware_training(quantized_model, config, X_train, y_train, X_val, y_val):
    """
    Perform Quantization-Aware Training

    Args:
        quantized_model: Quantized model
        config: Training configuration
        X_train, y_train: Training data
        X_val, y_val: Validation data

    Returns:
        Trained quantized model
    """
    quant_config = config['quantization']

    # Compile model
    quantized_model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-3),
        loss='mse',  # Simplified, use proper YOLO loss in production
        metrics=['mae']
    )

    # Callbacks
    callback_list = [
        callbacks.ModelCheckpoint(
            'quantization/yolo11_quantized_best.keras',
            save_best_only=True,
            monitor='val_loss'
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6
        ),
        callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        ),
        # HGQ callback for adaptive quantization
        hgq.callbacks.HGQCallback(
            update_freq=100,
            verbose=1
        )
    ]

    # Train model
    history = quantized_model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        batch_size=quant_config['batch_size'],
        epochs=quant_config['epochs'],
        callbacks=callback_list,
        verbose=1
    )

    return quantized_model, history


def evaluate_quantization(original_model, quantized_model, X_test, y_test):
    """
    Evaluate quantization impact

    Args:
        original_model: Original floating-point model
        quantized_model: Quantized model
        X_test, y_test: Test data

    Returns:
        Evaluation metrics
    """
    # Evaluate original model
    orig_loss, orig_mae = original_model.evaluate(X_test, y_test, verbose=0)

    # Evaluate quantized model
    quant_loss, quant_mae = quantized_model.evaluate(X_test, y_test, verbose=0)

    metrics = {
        'original': {'loss': orig_loss, 'mae': orig_mae},
        'quantized': {'loss': quant_loss, 'mae': quant_mae},
        'degradation': {
            'loss': (quant_loss - orig_loss) / orig_loss * 100,
            'mae': (quant_mae - orig_mae) / orig_mae * 100
        }
    }

    return metrics


def export_quantized_model(quantized_model, output_path):
    """
    Export quantized model for HLS4ML

    Args:
        quantized_model: Quantized model
        output_path: Path to save the model
    """
    # Save in Keras format
    quantized_model.save(output_path + '.keras')

    # Save quantization configuration
    hgq.save_config(quantized_model, output_path + '_config.json')

    # Export to ONNX for verification (optional)
    try:
        import tf2onnx
        onnx_model, _ = tf2onnx.convert.from_keras(quantized_model)
        with open(output_path + '.onnx', 'wb') as f:
            f.write(onnx_model.SerializeToString())
        print(f"ONNX model exported to {output_path}.onnx")
    except ImportError:
        print("tf2onnx not available, skipping ONNX export")


def main():
    """Main quantization workflow"""
    print("=" * 60)
    print("YOLO11 Model Quantization for Zynq-7020 FPGA")
    print("=" * 60)

    # Load configuration
    config = load_config()
    model_config = config['model']
    input_shape = tuple(model_config['input_shape'])
    num_classes = model_config['num_classes']

    print("\n[1/6] Creating original YOLO11 model...")
    original_model = create_yolo11(
        num_classes=num_classes,
        input_shape=input_shape
    )
    print(f"Model created with input shape: {input_shape}")

    print("\n[2/6] Converting to quantized model...")
    quantized_model = convert_to_quantized_model(original_model, config)
    print("Quantization applied successfully")

    print("\n[3/6] Creating dataset...")
    # In production, load real COCO dataset
    X_train, y_train = create_dummy_dataset(input_shape, num_classes, num_samples=800)
    X_val, y_val = create_dummy_dataset(input_shape, num_classes, num_samples=100)
    X_test, y_test = create_dummy_dataset(input_shape, num_classes, num_samples=100)
    print(f"Dataset created: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")

    print("\n[4/6] Starting Quantization-Aware Training...")
    quantized_model, history = quantization_aware_training(
        quantized_model, config, X_train, y_train, X_val, y_val
    )
    print("Training completed")

    print("\n[5/6] Evaluating quantization impact...")
    # Compile original model for evaluation
    original_model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    metrics = evaluate_quantization(original_model, quantized_model, X_test, y_test)

    print("\nEvaluation Results:")
    print(f"  Original Model - Loss: {metrics['original']['loss']:.4f}, MAE: {metrics['original']['mae']:.4f}")
    print(f"  Quantized Model - Loss: {metrics['quantized']['loss']:.4f}, MAE: {metrics['quantized']['mae']:.4f}")
    print(f"  Degradation - Loss: {metrics['degradation']['loss']:.2f}%, MAE: {metrics['degradation']['mae']:.2f}%")

    print("\n[6/6] Exporting quantized model...")
    os.makedirs('quantization', exist_ok=True)
    export_quantized_model(quantized_model, 'quantization/yolo11_quantized')
    print("Quantized model exported to quantization/")

    print("\n" + "=" * 60)
    print("Quantization completed successfully!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Run HLS4ML conversion: python scripts/hls4ml_conversion.py")
    print("2. Synthesize with Vivado")
    print("3. Deploy to PYNQ")


if __name__ == "__main__":
    main()
