"""Testing of main module."""
from src.men_men_engine_tayra.cli import main
from ._config_test import CONFIG_PATH, ONNX_PATH, TORCH_OUTPUT


def test_main(generate_jsonl):
    args: tuple[str, ...] = (
        '--config',
        str(CONFIG_PATH / 'config-main.json'),
        '-d',
        str(generate_jsonl['text_classification_test_data']),
        '-p',
        str(TORCH_OUTPUT / 'model_main.pth'),
        '--onnx',
        str(ONNX_PATH / 'model_main.onnx'),
    )
    main(*args)
    assert (ONNX_PATH / 'model_main.onnx').exists()
