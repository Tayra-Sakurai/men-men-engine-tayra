"""Existing PyTorch models and data loader."""
import torch
from torch.utils.data import IterableDataset

from .config import ConfigDict
from collections.abc import Sequence
from os import PathLike
from pathlib import Path
from typing import Any, TypedDict

import shutil
from tempfile import TemporaryDirectory

import numpy as np
import pydantic

from .models import MenMenClassificationConfig

type StrOrPath = PathLike[Any] | str


def load_config(
    config_path: StrOrPath
) -> ConfigDict:
    """Loads the JSON-styled configuration.

    Parameters
    ----------
    config_path : StrOrPath[Any]
        The path to the configuration file.

    Returns
    -------
    config : ConfigDict
        The configuration data.
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        config = pydantic.TypeAdapter(ConfigDict).validate_json(f.read())
        return config


class DataModel(TypedDict):
    """Data model.

    Parameters
    ----------
    Item : Sequence[float]
        The item vector.
    Category : int
        The classification.
    """
    Item: Sequence[float]
    Category: int


class StreamingJsonlDataset(IterableDataset[tuple[torch.Tensor, torch.Tensor]]):
    """JSONL streaming reader.

    Parameters
    ----------
    config : ConfigDict
        The configuration dictionary.
    data_path : StrOrPath
        The path to the data file.
    """
    def __init__(
        self,
        config: ConfigDict,
        data_path: StrOrPath
    ) -> None:
        super().__init__()
        self.config = config
        self.data_path = data_path

    def __iter__(self):
        classes = self.config['Classes']
        with TemporaryDirectory() as tmpdir:
            tmpfile = Path(tmpdir).resolve() / 'data.jsonl.tmp'
            dfile = shutil.copy(self.data_path, tmpfile)
            with open(dfile, 'r', encoding='utf-8') as file:
                for line in file:
                    data_model = pydantic.TypeAdapter(DataModel).validate_json(line)
                    ctg = data_model['Category']
                    y = classes.index(ctg)
                    x = np.array(data_model['Item'], dtype=np.float32)
                    yield torch.from_numpy(x), torch.tensor(y, dtype=torch.long)


def load_menmen_config(
    config_file: StrOrPath,
    *,
    in_dims: int = 128,
    hidden_dims: int = 64,
    dropout: float = 0.5
) -> MenMenClassificationConfig:
    """Loads the file and the given parameters to configure the model.

    Parameters
    ----------
    config_file : StrOrPath
        The configuration file path.
    in_dims : int, default=128
        The input vector dimensions.
    hidden_dims : int, default=64
        The hidden dimensions of vector data.
    dropout : float, default=0.5
        The probability of dropout.

    Returns
    -------
    config : MenMenClassificationConfig
        The configuration.
    """
    base_config = load_config(config_file)
    config = MenMenClassificationConfig(
        in_dims,
        hidden_dims,
        base_config['NumCategories'],
        dropout
    )
    return config
