"""PyTorch loading module."""
import torch
from pathlib import Path
import os
import shutil
from torch.utils.data import DataLoader, IterableDataset
import json

LOCAL_FOLDER = Path(os.environ["LOCALAPPDATA"]) / "MenMen"


class StreamingJsonlDataset(IterableDataset):
    def __init__(self, file_path: str) -> None:
        super().__init__()
        self.file_path = file_path

    def __iter__(self):
        shutil.copyfile(self.file_path, LOCAL_FOLDER / 'batch_data.jsonl.tmp')
        with open(LOCAL_FOLDER / 'batch_data.jsonl.tmp', 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    x = torch.tensor(row['Item'], dtype=torch.float32)
                    y = torch.tensor(row['Category'], dtype=torch.long)
                    yield x, y


def load_data(
    file_path: str
) -> DataLoader:
    """Loads the data from the selected file.

    Parameters
    ----------
    file_path : str
        The path to the data file.

    Returns
    -------
    loader : DataLoader
        The ``DataLoader`` instance.
    """
    dataset = StreamingJsonlDataset(file_path)
    loader = DataLoader(dataset, batch_size=32)
    return loader
