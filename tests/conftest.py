"""Configuration of data."""
import ollama
import pandas
import pytest
from ._config_test import DATA_PATH, ONNX_PATH, TORCH_OUTPUT
from pathlib import Path
from collections.abc import Sequence
from src.men_men_engine_tayra.loader import DataModel
import json


def embed_ollama(
    texts: Sequence[str]
) -> Sequence[Sequence[float]]:
    """Embeds the strings with Ollama.

    Parameters
    ----------
    texts : Sequence[str]
        The texts.

    Returns
    -------
    batch : Sequence[Sequence[float]]
        The vectors.
    """
    embedresult = ollama.embed(
        'qwen3-embedding:4b',
        texts,
        dimensions=128
    )
    batch = embedresult.embeddings
    return batch


@pytest.fixture
def generate_dirs() -> None:
    ONNX_PATH.mkdir(parents=True, exist_ok=True)
    TORCH_OUTPUT.mkdir(parents=True, exist_ok=True)


@pytest.fixture
def generate_jsonl(generate_dirs):
    """Configures the JSONL data files.

    Returns
    -------
    paths : dict[str, Path]
        The dataset names and path dictionary.
    """
    paths: dict[str, Path] = {}
    for csvfile in DATA_PATH.glob('**.csv'):
        df = pandas.read_csv(
            csvfile,
            header=1,
            encoding='utf_8_sig'
        )
        text_column = df.iloc[:,0]
        vectors = text_column.apply(embed_ollama)
        ndf = pandas.concat([df, vectors], axis=1)

        jsonl_name = csvfile.stem + '.jsonl'
        jsonl_file_path = csvfile.parent / jsonl_name
        paths[csvfile.stem] = jsonl_file_path
        with open(jsonl_file_path, 'w', encoding='utf-8', newline='\r\n') as jsonlfile:
            datamodels: list[DataModel] = []
            for category, vector in ndf.iloc[:,[1, -1]].itertuples(False):
                datamodel: DataModel = {
                    'Category': category,
                    'Item': vector[0],
                }
                datamodels.append(datamodel)
            jsonlfile.writelines(
                [
                    json.dumps(m) + '\n' for m in datamodels
                ]
            )
    return paths
