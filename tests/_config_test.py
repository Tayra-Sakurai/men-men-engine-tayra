"""Configurations for testing the package."""
from pathlib import Path

BASE_PATH = Path(__file__).resolve().parent.parent
SAMPLE_PATH = BASE_PATH / 'sample'
OUTPUT_PATH = BASE_PATH / 'outputs'

ONNX_PATH = OUTPUT_PATH / 'onnx'

TORCH_OUTPUT = OUTPUT_PATH / 'torch'
TORCH_INPUT = SAMPLE_PATH / 'torch'

CONFIG_PATH = SAMPLE_PATH / 'config'

DATA_PATH = SAMPLE_PATH / 'data'

DIMENSIONS_INPUT = 128
DIMENSIONS_HIDDEN = 64
