"""Configuration data store."""
import os
from pathlib import Path
from typing import TypedDict
import ctypes
from ctypes import wintypes
import uuid

# Constants about the mutex

MUTEX_NAME = 'Local\\MenMenEngineMutex'
STOP_EVENT_NAME = 'Local\\MenMenEngineStopEvent'
ERR_ALREADY_EXISTS = 183
INFINITE = 0xffffffff

# General configurations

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


class GUID(ctypes.Structure):
    _fields_ = [
        ('Data1', wintypes.DWORD),
        ('Data2', wintypes.WORD),
        ('Data3', wintypes.WORD),
        ('Data4', wintypes.BYTE * 8),
    ]


def _get_document_folder() -> Path:
    u = uuid.UUID("{FDD39AD0-238F-46AF-ADB4-6C85480369C7}")
    guid = GUID(
        u.time_low,
        u.time_mid,
        u.time_hi_version,
        (wintypes.BYTE * 8)(*u.bytes[8:])
    )

    SHGetKnownFolderPath = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.POINTER(GUID),
        wintypes.DWORD,
        wintypes.HANDLE,
        ctypes.POINTER(ctypes.c_void_p),
    )(("SHGetKnownFolderPath", ctypes.windll.shell32))

    CoTaskMemFree = ctypes.WINFUNCTYPE(
        None,
        ctypes.c_void_p,
    )(("CoTaskMemFree", ctypes.windll.ole32))

    path_ptr = ctypes.c_void_p()
    hr = SHGetKnownFolderPath(
        ctypes.byref(guid), 0, None, ctypes.byref(path_ptr)
    )

    if hr < 0:
        raise ctypes.WinError(hr)

    try:
        if path_ptr.value:
            return Path(ctypes.wstring_at(path_ptr.value)).resolve()
        else:
            raise TypeError('Invalid path.')
    finally:
        CoTaskMemFree(path_ptr)


CONFIG_LOCAL = os.getenv('MEN_MEN_CONFIG_DATA_PATH') or str(_get_document_folder() / 'MenMen')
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

if __name__ == '__main__':
    print(CONFIG_LOCAL)
