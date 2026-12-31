"""CLI tools."""
from .config import CONFIG_FILE, DATA_FILE_NAME, DATA_PATH, PYTORCH_FILE_NAME, PYTORCH_PATH, ONNX_FILE_NAME, ONNX_PATH, BATCH_SIZE
import argparse
from .models import MenMenClassificationConfig, MenMenClassificationModel
from .exportor import export_to_onnx
from .loader import StreamingJsonlDataset, load_menmen_config, load_config
from .trainer import train
from pathlib import Path
from torch.utils.data import DataLoader
import torch
from .mutex import acquire_single_instance_lock, start_stop_event_listener, release_mutex


def main(
    *args: str
) -> None:
    """The main CLI action.

    Parameters
    ----------
    *args : str
        The arguments.
    """
    mutex = acquire_single_instance_lock()


    def handle_stop():
        raise SystemExit()

    stop_event = start_stop_event_listener(handle_stop)

    try:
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
            '-t',
            '--torch-output',
            type=str,
            default=None,
            help='The .pth file output path. Defaults to --pytorch value.'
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
        dataset = StreamingJsonlDataset(load_config(ns.config), ns.data)
        dataloader = DataLoader(dataset, batch_size=BATCH_SIZE)
        model = MenMenClassificationModel(config)
        # if Path(ns.pytorch).exists():
        #     model.load_state_dict(torch.load(ns.pytorch, weights_only=True, map_location='cpu'), strict=False)
        train(model, dataloader, ns.epochs, ns.learning_rate)
        sample_input = torch.rand((ns.dims,), dtype=torch.float32),
        onnx_path = Path(ns.onnx).resolve().parent
        onnx_path.mkdir(parents=True, exist_ok=True)
        if Path(ns.onnx).resolve().exists():
            Path(ns.onnx).resolve().unlink()
        export_to_onnx(model, sample_input, ns.onnx)
        pth_path = Path(ns.torch_output or ns.pytorch).resolve().parent
        pth_path.mkdir(parents=True, exist_ok=True)
        # torch.save(model.state_dict(), ns.torch_output or ns.pytorch)
        Path(ns.data).unlink(missing_ok=True)
    except SystemExit as e:
        print(e)
    finally:
        if mutex:
            release_mutex(mutex)


if __name__ == '__main__':
    main()
