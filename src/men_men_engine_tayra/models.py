"""Model classes."""
import torch
from torch import nn
from dataclasses import dataclass


@dataclass(frozen=True)
class MenMenClassificationConfig:
    """The configuration of the module.

    Parameters
    ----------
    dim_vector : int
        The vector dimensions.
    dim_hidden : int
        The hidden dimensions of the transformer.
    num_classes : int
        The number of categories.
    dropout : float, default=0.5
        The probability of dropout.
    """
    dim_vector: int
    dim_hidden: int
    num_classes: int
    dropout: float = 0.5

    def __post_init__(self):
        if self.dim_vector <= 0:
            raise ValueError('dim_vector must be larger than 0.')
        if self.dim_hidden > self.dim_vector or self.dim_hidden <= 0:
            raise ValueError('dim_hidden must be between 1 and dim_vector.')
        if self.num_classes < 2:
            raise ValueError('num_classes must be 2 or more.')
        if self.dropout < 0 or self.dropout > 1:
            raise ValueError('dropout must be a valid probability.')


class MenMenClassificationModel(nn.Module):
    """Classification model for MenMen engine."""
    def __init__(self, config: MenMenClassificationConfig):
        super().__init__()
        self.config = config
        self.network = nn.Sequential(
            nn.Linear(config.dim_vector, config.dim_hidden),
            nn.GELU(),
            nn.Linear(config.dim_hidden, config.num_classes),
            nn.Dropout(config.dropout)
        )

    def forward(self, input: torch.Tensor):
        logit = self.network(input)
        return logit
