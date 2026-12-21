import json
import os
import runpy
import sys

# plt.show() in combine_results_to_grid blocks without a non-GUI backend (D-08)
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pytest
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Folder that holds PIPELINE.py / UTILS.py / Ollama.py (SHAPV5). Defaults to the repo root.
APP_DIR = os.path.abspath(os.environ.get("UNDERSPEC_APP_DIR", ROOT))
if not os.path.exists(os.path.join(APP_DIR, "PIPELINE.py")):
    pytest.exit(f"PIPELINE.py not found in {APP_DIR}. Set UNDERSPEC_APP_DIR to the SHAPV5 folder.", returncode=4)
sys.path.insert(0, APP_DIR)


def make_model(path, input_size=32, num_classes=3, favor_class=None):
    """Save a tiny Keras .h5 model. favor_class forces that class to be predicted."""
    import tensorflow as tf

    tf.keras.utils.set_random_seed(0)
    model = tf.keras.Sequential([
        tf.keras.layers.Input((input_size, input_size, 3)),
        tf.keras.layers.Conv2D(4, 3, activation="relu"),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(num_classes, activation="sigmoid" if num_classes == 1 else "softmax"),
    ])
    if favor_class is not None:
        bias = np.zeros(num_classes, dtype="float32")
        bias[favor_class] = 10
        model.layers[-1].bias.assign(bias)
    model.save(path)
    return path


def make_image(path, size=64):
    """Four coloured quadrants + noise, so LIME/SHAP find several super-pixels."""
    rng = np.random.default_rng(0)
    arr = np.zeros((size, size, 3), dtype=np.int32)
    h = size // 2
    arr[:h, :h] = (255, 0, 0)
    arr[:h, h:] = (0, 255, 0)
    arr[h:, :h] = (0, 0, 255)
    arr[h:, h:] = (255, 255, 0)
    arr = np.clip(arr + rng.integers(0, 30, arr.shape), 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path)
    return path


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    """Run inside an empty folder with models/ and images/, like a user would."""
    monkeypatch.chdir(tmp_path)
    os.makedirs("models")
    os.makedirs("images")
    make_image("images/img.png")
    return tmp_path


def fake_llm(image_path, mode="LIME"):
    return "**Model Name:** fake\n**Positive Feature Set (Green):** a\n**Negative Feature Set (Red):** b"


def run_pipeline(monkeypatch, args, llm=fake_llm, num_samples=50):
    """Run PIPELINE.py in-process with a fake LLM and few LIME samples; return its globals."""
    import Ollama
    import UTILS

    monkeypatch.setattr(UTILS, "NUM_SAMPLES", num_samples)
    monkeypatch.setattr(Ollama, "call_llm_for_response", llm)
    monkeypatch.setattr(sys, "argv", ["PIPELINE.py", *args])
    return runpy.run_path(os.path.join(APP_DIR, "PIPELINE.py"))


def read_result(path=None):
    import UTILS

    with open(path or UTILS.UNDERSPECDEG_PATH, encoding="utf-8") as f:
        return json.load(f)
