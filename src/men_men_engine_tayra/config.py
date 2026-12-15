"""Configuration data store."""
import os
from pathlib import Path
from typing import TypedDict


def config_menmen(
    **kwargs: str
) -> None:
    """Configure the environment variables for MenMen.

    Parameters
    ----------
    **kwargs : str
        The environment variables.
    """
    for env_name, env_value in kwargs.items():
        os.environ[f'MEN_MEN_{env_name}'] = env_value


CONFIG_LOCAL = os.getenv('MEN_MEN_CONFIG_DATA_PATH') or str(Path(os.environ['LOCALAPPDATA']) / 'MenMen')
CONFIG_FILE = str(Path(CONFIG_LOCAL) / 'config.json')
DEFAULT_DATA_PATH = str(Path(CONFIG_LOCAL) / 'data')
DEFAULT_PYTORCH_PATH = str(Path(CONFIG_LOCAL) / 'torch')
DEFAULT_ONNX_PATH = str(Path(CONFIG_LOCAL) / 'onnx')
DATA_PATH = os.getenv('MEN_MEN_DATA_PATH') or DEFAULT_DATA_PATH
PYTORCH_PATH = os.getenv('MEN_MEN_PYTORCH_PATH') or DEFAULT_PYTORCH_PATH
ONNX_PATH = os.getenv('MEN_MEN_ONNX_PATH') or DEFAULT_ONNX_PATH
DEFAULT_DIMS: int = 1 << 7
VECTOR_DIMS = int(os.getenv('MEN_MEN_VECTOR_DIMS') or DEFAULT_DIMS)


class ConfigDict(TypedDict):
    """The configuration dictionary.

    Parameters
    ----------
    Classes : list[int]
        The class numbers paired with the PyTorch class system.
    NumCategories : int
        The number of classes.
    """
    Classes: list[int]
    NumCategories: int


# File names
DATA_FILE_NAME = 'data.jsonl'
PYTORCH_FILE_NAME = 'model.pth'
ONNX_FILE_NAME = 'model.onnx'

BATCH_SIZE: int = 32
