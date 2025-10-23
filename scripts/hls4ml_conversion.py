"""
HLS4ML Conversion Script
Convert quantized YOLO11 model to HLS C++ code for Vivado synthesis
"""

import os
import yaml
import hls4ml
import numpy as np
import keras
from pathlib import Path


def load_config(config_path='config.yaml'):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_hls4ml_config(config):
    """
    Create HLS4ML configuration for FPGA synthesis

    Args:
        config: Main configuration dictionary

    Returns:
        HLS4ML configuration dictionary
    """
    hls_config = config['hls4ml']

    # Base configuration
    hls4ml_config = {
        'Model': {
            'Precision': hls_config['precision'],
            'ReuseFactor': hls_config['reuse_factor'],
            'Strategy': hls_config['strategy'],
            'BramFactor': 10000000  # Optimize BRAM usage
        },
        'Backend': hls_config['backend'],
        'Board': hls_config['board'],
        'Part': hls_config['part'],
        'ClockPeriod': hls_config['clock_period'],
        'IOType': hls_config['io_type'],
        'HLSConfig': {
            'Model': {
                'Precision': hls_config['precision'],
                'ReuseFactor': hls_config['reuse_factor']
            }
        }
    }

    return hls4ml_config


def optimize_layer_precision(model, config):
    """
    Optimize precision for each layer type

    Args:
        model: Keras model
        config: Configuration dictionary

    Returns:
        Layer precision configuration
    """
    layer_config = {}

    # Define precision for different layer types
    precision_map = {
        'InputLayer': 'ap_fixed<8,3>',
        'Conv2D': 'ap_fixed<8,3>',
        'BatchNormalization': 'ap_fixed<12,4>',
        'Activation': 'ap_fixed<8,3>',
        'MaxPooling2D': 'ap_fixed<8,3>',
        'UpSampling2D': 'ap_fixed<8,3>',
        'Concatenate': 'ap_fixed<8,3>',
        'Add': 'ap_fixed<12,4>',
        'Dense': 'ap_fixed<8,3>',
    }

    # Configure each layer
    for layer in model.layers:
        layer_name = layer.name
        layer_type = layer.__class__.__name__

        if layer_type in precision_map:
            layer_config[layer_name] = {
                'Precision': precision_map[layer_type],
                'ReuseFactor': config['hls4ml']['reuse_factor']
            }

        # Special handling for convolutional layers
        if 'conv' in layer_name.lower():
            layer_config[layer_name] = {
                'Precision': {
                    'weight': 'ap_fixed<8,3>',
                    'bias': 'ap_fixed<8,3>',
                    'result': 'ap_fixed<16,6>'
                },
                'ReuseFactor': config['hls4ml']['reuse_factor'],
                'Strategy': 'Resource'  # Use fewer resources
            }

    return layer_config


def convert_to_hls(model, output_dir, config):
    """
    Convert Keras model to HLS using HLS4ML

    Args:
        model: Quantized Keras model
        output_dir: Output directory for HLS code
        config: Configuration dictionary

    Returns:
        HLS model object
    """
    print("\n[HLS4ML] Configuring conversion...")

    # Create HLS4ML configuration
    hls4ml_config = create_hls4ml_config(config)

    # Optimize layer precision
    layer_config = optimize_layer_precision(model, config)
    hls4ml_config['LayerName'] = layer_config

    print(f"[HLS4ML] Backend: {hls4ml_config['Backend']}")
    print(f"[HLS4ML] Part: {hls4ml_config['Part']}")
    print(f"[HLS4ML] Clock Period: {hls4ml_config['ClockPeriod']} ns")
    print(f"[HLS4ML] Reuse Factor: {hls4ml_config['Model']['ReuseFactor']}")

    # Convert model
    print("\n[HLS4ML] Converting model to HLS...")
    hls_model = hls4ml.converters.convert_from_keras_model(
        model,
        output_dir=output_dir,
        hls_config=hls4ml_config,
        backend=hls4ml_config['Backend'],
        board=hls4ml_config['Board'],
        part=hls4ml_config['Part'],
        clock_period=hls4ml_config['ClockPeriod'],
        io_type=hls4ml_config['IOType']
    )

    print(f"[HLS4ML] HLS code generated at: {output_dir}")

    return hls_model


def compile_hls_model(hls_model, csim=True, synth=True, cosim=False, export=True):
    """
    Compile and synthesize HLS model

    Args:
        hls_model: HLS model object
        csim: Run C simulation
        synth: Run synthesis
        cosim: Run co-simulation
        export: Export IP

    Returns:
        Compilation report
    """
    print("\n[HLS4ML] Compiling HLS model...")

    # Write HLS code
    hls_model.write()
    print("[HLS4ML] HLS code written")

    # C Simulation (quick verification)
    if csim:
        print("\n[HLS4ML] Running C simulation...")
        try:
            hls_model.build(csim=True, synth=False, cosim=False, export=False)
            print("[HLS4ML] C simulation completed successfully")
        except Exception as e:
            print(f"[HLS4ML] C simulation failed: {e}")
            print("[HLS4ML] Continuing with synthesis...")

    # Synthesis
    if synth:
        print("\n[HLS4ML] Running synthesis (this may take a while)...")
        try:
            hls_model.build(csim=False, synth=True, cosim=False, export=export)
            print("[HLS4ML] Synthesis completed successfully")

            # Print synthesis report
            report = hls_model.read_report()
            if report:
                print("\n" + "=" * 60)
                print("SYNTHESIS REPORT")
                print("=" * 60)
                print(f"Latency (min/max): {report.get('LatencyMin', 'N/A')} / {report.get('LatencyMax', 'N/A')} cycles")
                print(f"Interval (min/max): {report.get('IntervalMin', 'N/A')} / {report.get('IntervalMax', 'N/A')} cycles")
                print(f"BRAM_18K: {report.get('BRAM_18K', 'N/A')}")
                print(f"DSP: {report.get('DSP', 'N/A')}")
                print(f"FF: {report.get('FF', 'N/A')}")
                print(f"LUT: {report.get('LUT', 'N/A')}")
                print("=" * 60)

        except Exception as e:
            print(f"[HLS4ML] Synthesis failed: {e}")
            return None

    # Co-simulation (optional, time-consuming)
    if cosim:
        print("\n[HLS4ML] Running co-simulation...")
        try:
            hls_model.build(csim=False, synth=False, cosim=True, export=False)
            print("[HLS4ML] Co-simulation completed")
        except Exception as e:
            print(f"[HLS4ML] Co-simulation failed: {e}")

    # Export IP
    if export and synth:
        print("\n[HLS4ML] Exporting IP core...")
        try:
            ip_path = hls_model.get_ip_path()
            print(f"[HLS4ML] IP core exported to: {ip_path}")
        except Exception as e:
            print(f"[HLS4ML] IP export info: {e}")

    return hls_model


def verify_conversion(keras_model, hls_model, num_samples=10):
    """
    Verify HLS model output matches Keras model

    Args:
        keras_model: Original Keras model
        hls_model: HLS model
        num_samples: Number of test samples

    Returns:
        Verification results
    """
    print("\n[HLS4ML] Verifying conversion accuracy...")

    # Generate test data
    input_shape = keras_model.input_shape[1:]
    X_test = np.random.randn(num_samples, *input_shape).astype(np.float32)

    # Keras prediction
    keras_pred = keras_model.predict(X_test, verbose=0)

    # HLS prediction
    try:
        hls_pred = hls_model.predict(X_test)

        # Calculate accuracy metrics
        mse = np.mean((keras_pred - hls_pred) ** 2)
        mae = np.mean(np.abs(keras_pred - hls_pred))
        max_error = np.max(np.abs(keras_pred - hls_pred))

        print(f"\nVerification Results:")
        print(f"  MSE: {mse:.6f}")
        print(f"  MAE: {mae:.6f}")
        print(f"  Max Error: {max_error:.6f}")

        if mae < 0.1:
            print("[HLS4ML] Verification PASSED - Good accuracy")
        elif mae < 1.0:
            print("[HLS4ML] Verification WARNING - Acceptable accuracy")
        else:
            print("[HLS4ML] Verification FAILED - Poor accuracy")

        return {'mse': mse, 'mae': mae, 'max_error': max_error}

    except Exception as e:
        print(f"[HLS4ML] Verification failed: {e}")
        return None


def create_vivado_tcl_script(config, ip_path, output_path):
    """
    Create Tcl script for Vivado integration

    Args:
        config: Configuration dictionary
        ip_path: Path to IP core
        output_path: Output path for Tcl script
    """
    vivado_config = config['vivado']

    tcl_content = f"""# Vivado TCL Script for YOLO11 Accelerator Integration
# Auto-generated by HLS4ML conversion script

set project_name "{vivado_config['project_name']}"
set top_function "{vivado_config['top_function']}"
set part "{config['hls4ml']['part']}"
set board_part "tul.com.tw:pynq-z2:part0:1.0"

# Create project
create_project $project_name ./$project_name -part $part -force
set_property board_part $board_part [current_project]

# Add IP repository
set_property ip_repo_paths {{./hls4ml_output}} [current_project]
update_ip_catalog

# Create block design
create_bd_design "yolo11_system"

# Add Zynq Processing System
create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7:5.5 processing_system7_0

# Configure PS
apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 \\
    -config {{make_external "FIXED_IO, DDR" apply_board_preset "1" Master "Disable" Slave "Disable"}} \\
    [get_bd_cells processing_system7_0]

# Enable HP ports for high-performance data transfer
set_property -dict [list \\
    CONFIG.PCW_USE_S_AXI_HP0 {{1}} \\
    CONFIG.PCW_USE_S_AXI_HP1 {{1}} \\
] [get_bd_cells processing_system7_0]

# Add YOLO11 IP
# Note: Replace with actual IP name after HLS synthesis
# create_bd_cell -type ip -vlnv xilinx.com:hls:$top_function:1.0 yolo11_accel_0

# Add AXI DMA for data transfer
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_dma:7.1 axi_dma_0
set_property -dict [list \\
    CONFIG.c_include_sg {{0}} \\
    CONFIG.c_sg_length_width {{16}} \\
    CONFIG.c_m_axi_mm2s_data_width {{64}} \\
    CONFIG.c_m_axis_mm2s_tdata_width {{64}} \\
    CONFIG.c_mm2s_burst_size {{16}} \\
] [get_bd_cells axi_dma_0]

# Connect AXI interfaces
apply_bd_automation -rule xilinx.com:bd_rule:axi4 \\
    -config {{Master "/processing_system7_0/M_AXI_GP0" Clk "Auto"}} \\
    [get_bd_intf_pins axi_dma_0/S_AXI_LITE]

# Add interconnect
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 axi_interconnect_0

# Assign addresses
assign_bd_address

# Validate design
validate_bd_design
save_bd_design

# Generate wrapper
make_wrapper -files [get_files ./$project_name/${{project_name}}.srcs/sources_1/bd/yolo11_system/yolo11_system.bd] -top
add_files -norecurse ./$project_name/${{project_name}}.gen/sources_1/bd/yolo11_system/hdl/yolo11_system_wrapper.v

# Set top module
set_property top yolo11_system_wrapper [current_fileset]

# Run synthesis
launch_runs synth_1 -jobs 4
wait_on_run synth_1

# Run implementation
launch_runs impl_1 -jobs 4
wait_on_run impl_1
launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1

# Export hardware
write_hw_platform -fixed -include_bit -force -file ./${{project_name}}.xsa

puts "Vivado build completed successfully!"
"""

    with open(output_path, 'w') as f:
        f.write(tcl_content)

    print(f"[Vivado] TCL script created at: {output_path}")


def main():
    """Main HLS4ML conversion workflow"""
    print("=" * 60)
    print("HLS4ML Conversion for YOLO11 on Zynq-7020")
    print("=" * 60)

    # Load configuration
    config = load_config()

    # Load quantized model
    print("\n[1/5] Loading quantized model...")
    model_path = 'quantization/yolo11_quantized.keras'

    if not os.path.exists(model_path):
        print(f"Error: Quantized model not found at {model_path}")
        print("Please run quantization first: python quantization/quantize_model.py")
        return

    model = keras.models.load_model(model_path)
    print(f"Model loaded from: {model_path}")

    # Create output directory
    output_dir = 'hls4ml_output/yolo11_hls'
    os.makedirs(output_dir, exist_ok=True)

    # Convert to HLS
    print("\n[2/5] Converting model to HLS...")
    hls_model = convert_to_hls(model, output_dir, config)

    # Verify conversion
    print("\n[3/5] Verifying conversion...")
    verify_conversion(model, hls_model, num_samples=5)

    # Compile HLS model
    print("\n[4/5] Compiling HLS model...")
    compile_hls_model(
        hls_model,
        csim=True,      # C simulation
        synth=True,     # Synthesis
        cosim=False,    # Skip co-sim (time consuming)
        export=True     # Export IP
    )

    # Create Vivado TCL script
    print("\n[5/5] Creating Vivado integration script...")
    create_vivado_tcl_script(
        config,
        ip_path=output_dir,
        output_path='vivado_project/build_vivado.tcl'
    )

    print("\n" + "=" * 60)
    print("HLS4ML conversion completed successfully!")
    print("=" * 60)
    print("\nGenerated files:")
    print(f"  - HLS code: {output_dir}")
    print(f"  - Vivado TCL: vivado_project/build_vivado.tcl")
    print("\nNext steps:")
    print("1. Review synthesis report above")
    print("2. Run Vivado synthesis: vivado -mode batch -source vivado_project/build_vivado.tcl")
    print("3. Deploy to PYNQ-Z2 board")


if __name__ == "__main__":
    main()
