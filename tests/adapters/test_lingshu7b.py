import numpy as np
import pytest

from common.runner import PredictionError

from common.datasets import Scan
from common.schema import full_prompt
from models.lingshu7b.run import LingshuAdapter

FENCED = '```json\n{"diagnosis_name": "tumor", "modality": "MRI"}\n```'


def _scan(dataset="molab"):
    return Scan(dataset, "p1", "p1.nii.gz", ["p1.nii.gz"])


def _volume():
    return np.random.default_rng(0).random((40, 64, 64), dtype=np.float32)


def _run(monkeypatch, output, dataset="molab"):
    adapter = LingshuAdapter()
    calls = []

    def fake_generate(images, text):
        calls.append((images, text))
        return output

    monkeypatch.setattr(adapter, "_generate", fake_generate)
    values, details = adapter.predict(_scan(dataset), [_volume()])
    return values, details, calls


def test_inputs_are_8_rgb_448(monkeypatch):
    _, details, calls = _run(monkeypatch, FENCED)
    images, text = calls[0]
    assert len(images) == 8
    assert all(im.mode == "RGB" and im.size == (448, 448) for im in images)
    assert text.endswith(full_prompt("molab"))
    assert details["prompt"] == text
    assert len(details["slices"]) == 8


def test_parses_fenced_json(monkeypatch):
    values, details, _ = _run(monkeypatch, FENCED)
    assert values["diagnosis_name"] == "tumor"
    assert details["raw"] == FENCED


def test_invalid_json_is_an_error_that_keeps_the_answer(monkeypatch):
    with pytest.raises(PredictionError, match="no usable JSON") as e:
        _run(monkeypatch, "I cannot tell.")
    assert e.value.details["problems"] and e.value.details["raw"] == "I cannot tell."
