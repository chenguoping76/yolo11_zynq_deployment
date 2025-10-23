"""
YOLO11 PYNQ Package Setup
Install package for PYNQ-Z2 board
"""

from setuptools import setup, find_packages
import os

# Read long description
with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# Package data files
data_files = []

# Add bitstream and overlay files
overlay_files = []
if os.path.exists('overlays'):
    for root, dirs, files in os.walk('overlays'):
        for file in files:
            if file.endswith(('.bit', '.hwh', '.tcl')):
                overlay_files.append(os.path.join(root, file))

setup(
    name="yolo11_pynq",
    version="1.0.0",
    author="YOLO11 FPGA Team",
    description="YOLO11 Object Detection Accelerator for PYNQ-Z2",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/yolo11-pynq",
    packages=find_packages(),
    package_data={
        '': ['*.bit', '*.hwh', '*.tcl', '*.py'],
    },
    install_requires=[
        'pynq>=3.0.0',
        'numpy>=1.19.0',
        'opencv-python>=4.5.0',
        'pillow>=8.0.0',
        'matplotlib>=3.3.0',
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: POSIX :: Linux",
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires='>=3.6',
    entry_points={
        'console_scripts': [
            'yolo11-demo=demos.demo:main',
        ],
    },
)
