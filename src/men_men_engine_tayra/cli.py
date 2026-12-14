"""CLI tools."""
from .config import CONFIG_FILE, DATA_FILE_NAME, DATA_PATH, PYTORCH_FILE_NAME, PYTORCH_PATH, ONNX_FILE_NAME, ONNX_PATH
import argparse
from .models import MenMenClassificationConfig, MenMenClassificationModel
from .exportor import export_to_onnx
from .loader import StreamingJsonlDataset, load_menmen_config
from .trainer import train
from pathlib import Path
from torch.utils.data import DataLoader
import torch


def main(
    *args: str
) -> None:
    """The main CLI action.

    Parameters
    ----------
    *args : str
        The arguments.
    """
    parser = argparse.ArgumentParser(
        description='Trains the model.'
    )
    parser.add_argument(
        '-c',
        '--config',
        type=str,
        default=CONFIG_FILE,
        help='The configuration json file path.'
    )
    parser.add_argument(
        '-d',
        '--data',
        type=str,
        default=str(Path(DATA_PATH) / DATA_FILE_NAME),
        help='The data file path.'
    )
    parser.add_argument(
        '-p',
        '--pytorch',
        type=str,
        default=str(Path(PYTORCH_PATH) / PYTORCH_FILE_NAME),
        help='The .pth file store.'
    )
    parser.add_argument(
        '-o',
        '--onnx',
        type=str,
        default=str(Path(ONNX_PATH) / ONNX_FILE_NAME),
        help='The ONNX export path.'
    )
    parser.add_argument(
        '-n',
        '--dims',
        default=128,
        type=int,
        help='The number of dimensions of vector.'
    )
    parser.add_argument(
        '-r',
        '--reduced',
        default=64,
        type=int,
        help='The number of reduced dimensions of vector data.'
    )
    parser.add_argument(
        '--dropout',
        type=float,
        default=0.5,
        help='The probability of dropout.'
    )
    parser.add_argument(
        '-e',
        '--epochs',
        type=int,
        default=10,
        help='The number of epochs.'
    )
    parser.add_argument(
        '-l',
        '--learning-rate',
        type=float,
        default=1e-3,
        help='The learning rate'
    )
    ns = parser.parse_args(args) if len(args) > 0 else parser.parse_args()
    config: MenMenClassificationConfig = load_menmen_config(ns.config, in_dims=ns.dims, hidden_dims=ns.reduced, dropout=ns.dropout)
    dataset = StreamingJsonlDataset(ns.config, ns.data)
    dataloader = DataLoader(dataset)
    model = MenMenClassificationModel(config)
    if Path(ns.pytorch).exists():
        model.load_state_dict(torch.load(ns.pytorch, weights_only=True, map_location='cpu'), strict=False)
    train(model, dataloader, ns.epochs, ns.learning_rate)
    sample_input = torch.rand((ns.dims,), dtype=torch.float32),
    export_to_onnx(model, sample_input, ns.onnx)
    torch.save(model, ns.pytorch)


if __name__ == '__main__':
    main()
