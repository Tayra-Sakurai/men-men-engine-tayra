"""PyTorch learning module"""
from typing import Any

from torch import nn
import torch

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ClassificationConfig:
    """Represents the classification task parameters.

    Parameters
    ----------
    in_dim : int, default=128
        The input tensor dimension size.
    hidden_dim : int, default=64
        The hidden dimension size used during the process.
    num_classes : int
        The number of classes.
    dropout : float
        The probablity of dropout.
    """

    num_classes: int
    dropout: float
    in_dim: int = 128
    hidden_dim: int = 64

    def __post_init__(self) -> None:
        if self.num_classes < 2:
            raise ValueError('num_classes must be more than 2')
        if self.dropout >= 1 or self.dropout <= 0:
            raise ValueError('dropout must be an effective probability.')
        if self.in_dim <= 0:
            raise ValueError('in_dim must be larger than 0.')
        if self.hidden_dim >= self.in_dim or self.hidden_dim <= 0:
            raise ValueError('hidden_dim must be smaller than in_dim and larger than 0.')


class ClassificationModule(nn.Module):
    def __init__(self, config: ClassificationConfig):
        super().__init__()
        self.config = config
        self.network = nn.Sequential(
            nn.Linear(config.in_dim, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.num_classes)
        )

    def forward(self, x: Any):
        logit = self.network(x)
        return logit


def to_tensor(
    array: np.typing.NDArray[np.floating[Any]],
    *,
    device: torch.device | str = 'cpu'
) -> torch.Tensor:
    """Converts numpy array into float 32 tensor.

    Parameters
    ----------
    array : NDArray[floating[Any]]
        The input array to be converted.
    device : device | str, default='cpu'
        The device selector.

    Returns
    -------
    tensor : Tensor
        The converted tensor.
    """
    np_f32: np.typing.NDArray[np.float32] = np.asarray(array, dtype=np.float32)
    return torch.from_numpy(np_f32)
