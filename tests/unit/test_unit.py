"""Unit tests UT-01..UT-11 (see docs/TEST_PLAN.md). No real model or Ollama needed."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from UTILS import DISTANCE_METHOD_DICT, compute_cosine_distance, get_lime_mask, get_shap_mask, num_class_call, parse_arg


def distance(a, b):
    return compute_cosine_distance(np.array(a, dtype=bool), np.array(b, dtype=bool), "cat")[0]


@pytest.mark.parametrize(
    "mask_a, mask_b, expected",
    [
        ([1, 1, 0, 0], [1, 1, 0, 0], 0.0),
        ([1, 0, 0, 0], [0, 1, 0, 0], 1.0),
        ([1, 1, 0, 0], [1, 0, 1, 0], 0.5),
    ],
    ids=["UT-01 identical", "UT-02 disjoint", "UT-03 half overlap"],
)
def test_cosine_distance_known_values(mask_a, mask_b, expected):
    assert distance(mask_a, mask_b) == pytest.approx(expected, abs=1e-6)


def test_ut04_cosine_distance_is_symmetric_and_between_0_and_1():
    rng = np.random.default_rng(0)
    for _ in range(100):
        a = rng.random((8, 8)) > 0.5
        b = rng.random((8, 8)) > 0.5
        a[0, 0] = b[0, 0] = True  # empty masks are UT-05
        ab, ba = distance(a, b), distance(b, a)
        assert ab == pytest.approx(ba)
        assert -1e-6 <= ab <= 1 + 1e-6


def test_ut05_empty_mask_raises_value_error():
    with pytest.raises(ValueError):
        distance([0, 0, 0, 0], [1, 0, 0, 0])


def fake_lime_explanation(weights, segments):
    return SimpleNamespace(local_exp={0: list(weights.items())}, segments=np.array(segments))


def test_ut06_lime_mask_splits_positive_and_negative():
    exp = fake_lime_explanation({0: 0.5, 1: -0.3, 2: 0.2, 3: -0.1}, [[0, 1], [2, 3]])
    pos, neg = get_lime_mask(exp, 0, num_features=5)
    assert pos.tolist() == [[True, False], [True, False]]
    assert neg.tolist() == [[False, True], [False, True]]


def test_ut07_lime_mask_keeps_only_strongest_n():
    segments = np.arange(20).reshape(4, 5)
    weights = {i: i + 1.0 for i in range(10)}             # features 0..9: +1..+10
    weights.update({i: -(i - 9.0) for i in range(10, 20)})  # features 10..19: -1..-10
    pos, neg = get_lime_mask(fake_lime_explanation(weights, segments), 0, num_features=5)
    assert set(segments[pos].tolist()) == {5, 6, 7, 8, 9}
    assert set(segments[neg].tolist()) == {15, 16, 17, 18, 19}
    assert not (pos & neg).any()


def test_ut08_shap_mask_averages_channels_and_superpixels():
    # pixel SHAP per RGB channel; segment 0 = top row, segment 1 = bottom row
    values = np.array([
        [[3.0, 0.0, 0.0], [-0.2, -0.2, -0.2]],  # RGB means 1.0, -0.2 -> segment 0 mean +0.4
        [[-0.5, -0.5, -0.5], [0.1, 0.1, 0.1]],  # -0.5, 0.1 -> segment 1 mean -0.2
    ])
    shap_values = SimpleNamespace(values=values[np.newaxis, ..., np.newaxis])  # (1, H, W, 3, 1)
    segments = np.array([[0, 0], [1, 1]])

    pos, neg = get_shap_mask(shap_values, segments, num_features=5)
    assert pos.tolist() == [[True, True], [False, False]]
    assert neg.tolist() == [[False, False], [True, True]]


@pytest.mark.parametrize(
    "output_shape, expected",
    [((None, 10), (10, False)), ((None, 1), (1, True))],
    ids=["multi-class", "binary"],
)
def test_ut09_num_class_call(output_shape, expected):
    assert num_class_call(SimpleNamespace(output_shape=output_shape)) == expected


@pytest.mark.parametrize(
    "argv",
    [["--images", "x.jpg"], ["--models", "m.h5"], []],
    ids=["no --models", "no --images", "no args"],
)
def test_ut10_missing_required_args_exit_with_usage(monkeypatch, capsys, argv):
    monkeypatch.setattr(sys, "argv", ["PIPELINE.py", *argv])
    with pytest.raises(SystemExit) as exc:
        parse_arg()
    assert exc.value.code == 2
    assert "usage" in capsys.readouterr().err


@pytest.mark.xfail(strict=True, reason="D-10: --method other is accepted but maps to None")
def test_ut11_every_accepted_method_is_implemented(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["PIPELINE.py", "--models", "m.h5", "--images", "x.jpg", "--method", "other"])
    try:
        args = parse_arg()
    except SystemExit:
        return  # rejecting an unimplemented method is also fine
    assert callable(DISTANCE_METHOD_DICT[args.method])
