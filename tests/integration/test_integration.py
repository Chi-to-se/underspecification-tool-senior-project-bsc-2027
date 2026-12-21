"""Integration tests IT-01..IT-05 (see docs/TEST_PLAN.md).

Run the real PIPELINE.py with tiny models built in the test and a fake LLM.
Tests marked xfail(strict=True) document a known defect: when the dev fixes it,
the test starts passing, pytest reports XPASS as a failure, and you remove the marker.
"""
import os
import shutil
import sys

import pytest

import UTILS
from conftest import make_model, read_result, run_pipeline

IMG = ["--images", "images/img.png"]


def test_it01_identical_models_have_distance_zero_for_lime_and_shap(workdir, monkeypatch):
    make_model("models/a.h5")
    shutil.copy("models/a.h5", "models/b.h5")
    run_pipeline(monkeypatch, ["--models", "models/a.h5", "models/b.h5", *IMG])

    result = read_result()
    for method in ("lime", "shap"):
        [pair] = result[method]
        assert (pair["model_a"], pair["model_b"]) == ("a", "b")
        assert pair["details"][0]["image_name"] == "img"
        assert pair["details"][0]["instance_level_underspecification_degree"] == pytest.approx(0, abs=1e-6)
        assert pair["class_level_underspecification_degree"] == pytest.approx(0, abs=1e-6)


@pytest.mark.xfail(raises=ValueError, strict=True, reason="D-02: masks of different size crash np.dot")
def test_it02_models_with_different_input_size_can_be_compared(workdir, monkeypatch):
    make_model("models/small.h5", input_size=32)
    make_model("models/big.h5", input_size=64)
    run_pipeline(monkeypatch, ["--models", "models/small.h5", "models/big.h5", *IMG, "--lime"])

    assert read_result()["lime"][0]["class_level_underspecification_degree"] is not None


@pytest.mark.xfail(raises=IndexError, strict=True, reason="D-05: short labels file gives IndexError")
def test_it03_labels_file_shorter_than_classes_gives_clear_error(workdir, monkeypatch):
    make_model("models/m.h5", num_classes=3, favor_class=2)
    os.makedirs("labels")
    with open("labels/m.txt", "w") as f:
        f.write("cat\ndog\n")  # no name for class 2

    with pytest.raises(ValueError, match="label"):
        run_pipeline(monkeypatch, ["--models", "models/m.h5", *IMG, "--labels", "labels/m.txt", "--lime"])


def test_it04_ollama_down_does_not_crash_the_run(workdir, monkeypatch):
    def llm_down(image_path, mode="LIME"):
        raise ConnectionError("Ollama is not running")

    texts = []
    original = UTILS.plot_and_save_lime_comparison

    def spy(*args, **kwargs):
        texts.append(kwargs.get("ollama_text"))
        return original(*args, **kwargs)

    monkeypatch.setattr(UTILS, "plot_and_save_lime_comparison", spy)
    make_model("models/m.h5")
    run_pipeline(monkeypatch, ["--models", "models/m.h5", *IMG, "--lime", "--llm"], llm=llm_down)

    assert texts[-1].startswith("[LLM Error]")
    assert os.path.exists(os.path.join(UTILS.SAVE_DIR, "result_LIME_m_img.png"))
    assert os.path.exists(UTILS.UNDERSPECDEG_PATH)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only path format")
@pytest.mark.xfail(strict=True, reason="D-04: names are split on '/' only")
def test_it05_windows_backslash_paths(workdir, monkeypatch):
    make_model("models/m.h5")
    run_pipeline(monkeypatch, ["--models", "models\\m.h5", "--images", "images\\img.png", "--lime"])

    assert os.path.exists(os.path.join(UTILS.SAVE_DIR, "result_LIME_m_img.png"))
