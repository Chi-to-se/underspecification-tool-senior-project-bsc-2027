"""System tests ST-01..ST-03 and LLM-01 (see docs/TEST_PLAN.md).

Use the real models/images/labels shipped in the SHAPV5 folder (UNDERSPEC_APP_DIR).
They are copied into a temp folder, so the run never writes into the app folder.
LLM-01 also needs Ollama with gemma4:12b. Slow: full LIME (1000 samples) + SHAP runs.
"""
import glob
import json
import os
import shutil
import subprocess
import sys

import pytest

from conftest import APP_DIR

DATA = [
    "models/xception.h5", "models/resnet.h5",
    "images/dog.avif", "images/cat.jpg",
    "labels/xception_labels.txt", "labels/resnet_labels.txt",
]
FULL_ARGS = [
    "--models", "models/xception.h5", "models/resnet.h5",
    "--images", "images/dog.avif", "images/cat.jpg",
    "--labels", "labels/xception_labels.txt", "labels/resnet_labels.txt",
]
LLM_MODEL = "gemma4:12b"

pytestmark = [
    pytest.mark.system,
    pytest.mark.skipif(
        not all(os.path.exists(os.path.join(APP_DIR, p)) for p in DATA),
        reason="real models/images/labels not found in UNDERSPEC_APP_DIR",
    ),
]


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    work = tmp_path_factory.mktemp("system")
    for p in DATA:
        os.makedirs(work / os.path.dirname(p), exist_ok=True)
        shutil.copy(os.path.join(APP_DIR, p), work / p)
    return work


def run_cli(cwd, args):
    """Run PIPELINE.py like a user; return (process, newest results/run_* folder)."""
    proc = subprocess.run(
        [sys.executable, os.path.join(APP_DIR, "PIPELINE.py"), *args],
        # utf-8: Windows defaults to cp1252 and the reader thread dies on rich/tqdm output
        cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace",
        env={**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"},
    )
    runs = sorted(glob.glob(os.path.join(cwd, "results", "run_*")))
    return proc, runs[-1] if runs else None


def load_json(run_dir):
    with open(os.path.join(run_dir, "underspec_degree_result.json"), encoding="utf-8") as f:
        return json.load(f)


def degrees(result):
    return {
        (method, d["image_name"]): d["instance_level_underspecification_degree"]
        for method in ("lime", "shap")
        for d in result[method][0]["details"]
    }


@pytest.fixture(scope="module")
def full_run(data_dir):
    return run_cli(data_dir, FULL_ARGS)


def test_st01_two_models_two_images_lime_and_shap(full_run):
    proc, run_dir = full_run
    assert proc.returncode == 0, proc.stderr[-3000:]

    for method in ("LIME", "SHAP"):
        for model in ("xception", "resnet"):
            for image in ("dog", "cat"):
                assert os.path.exists(os.path.join(run_dir, f"result_{method}_{model}_{image}.png"))
    assert os.path.exists(os.path.join(run_dir, "combined_lime_results.png"))
    assert os.path.exists(os.path.join(run_dir, "combined_shap_results.png"))

    result = load_json(run_dir)
    for method in ("lime", "shap"):
        [pair] = result[method]
        assert (pair["model_a"], pair["model_b"]) == ("xception", "resnet")
        values = [d["instance_level_underspecification_degree"] for d in pair["details"]]
        assert {d["image_name"] for d in pair["details"]} == {"dog", "cat"}
        assert all(-1e-6 <= v <= 1 + 1e-6 for v in values)
        assert pair["class_level_underspecification_degree"] == pytest.approx(sum(values) / len(values))


def test_st02_single_model_lime_only(data_dir):
    proc, run_dir = run_cli(data_dir, ["--models", "models/xception.h5", "--images", "images/cat.jpg", "--lime"])
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert "must be from 2 models" in proc.stdout

    result = load_json(run_dir)
    assert result["lime"] is None and result["shap"] is None
    assert os.path.exists(os.path.join(run_dir, "result_LIME_xception_cat.png"))
    assert not glob.glob(os.path.join(run_dir, "result_SHAP_*"))


def test_st03_same_input_gives_same_distances(data_dir, full_run):
    first_proc, first_dir = full_run
    assert first_proc.returncode == 0, "ST-01 run failed"
    proc, second_dir = run_cli(data_dir, FULL_ARGS)
    assert proc.returncode == 0, proc.stderr[-3000:]

    first, second = degrees(load_json(first_dir)), degrees(load_json(second_dir))
    assert first.keys() == second.keys()
    for key in first:
        assert second[key] == pytest.approx(first[key], abs=1e-6), key


def test_llm01_answer_has_required_sections(full_run):
    ollama = pytest.importorskip("ollama")
    try:
        names = [m.model for m in ollama.list().models]
    except Exception:
        pytest.skip("Ollama is not running")
    if LLM_MODEL not in names:
        pytest.skip(f"{LLM_MODEL} not pulled in Ollama (ollama pull {LLM_MODEL})")
    from Ollama import call_llm_for_response

    _, run_dir = full_run
    for mode in ("LIME", "SHAP"):
        report = os.path.join(run_dir, f"result_{mode}_xception_dog.png")
        for _ in range(2):  # temperature=1, so check more than one answer
            answer = call_llm_for_response(report, mode=mode)
            assert "Model Name:" in answer
            assert "Positive Feature Set" in answer
            assert "Negative Feature Set" in answer
