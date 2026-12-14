"""ONNX exporting module."""
from os import PathLike
import torch
import torch.onnx
from torch import nn
from typing import Any

type StrPath = str | PathLike[Any]


def export_to_onnx(
    model: nn.Module,
    sample_input: tuple[torch.Tensor, ...],
    file_path: StrPath
) -> None:
    """Exports the model in ONNX format.

    Parameters
    ----------
    model : nn.Module
        The model in PyTorch format.
    sample_input: tuple of Tensors
        The sample input which represents the format of input.
    file_path : StrPath
        The file output path.

    Raises
    ------
    TypeError
        The export did not go successfully.
    """
    model.eval()
    onnx_program = torch.onnx.export(model, sample_input, dynamo=True, input_names=['input'], output_names=['output'])
    if not onnx_program:
        raise TypeError('Invalid ONNX export operation.')
    onnx_program.save(file_path)
