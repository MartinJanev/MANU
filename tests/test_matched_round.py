import json
from types import SimpleNamespace

import pytest

from extensions.cross_modality import run


def test_paper_path_rejects_absent_inputs_before_creating_run(tmp_path):
    assets = tmp_path / "assets.json"
    assets.write_text(json.dumps({"model": str(tmp_path), "revision": run.MODELS["hulu"][1]}))
    target = tmp_path / "new-results"
    with pytest.raises(ValueError, match="no scan files"):
        run.main(["hulu", "--assets", str(assets), "--results", str(target),
                  "--matched-round", "--data", str(tmp_path / "missing")])
    assert not target.exists()


def test_check_inputs_does_not_silently_drop_unlabelled_ct(tmp_path, monkeypatch):
    scan = tmp_path / "scan.nii.gz"
    scan.write_bytes(b"synthetic")
    split_map = {s: {d: ["id"] for d in run.runner.DATASETS} for s in ("dev", "paper")}
    monkeypatch.setattr(run, "find_scans", lambda *a, **kw: [
        SimpleNamespace(patient="id", files=[scan], image_path="scan.nii.gz"),
    ])
    monkeypatch.setattr(run, "ground_truth", lambda *a: {"abnormalities": None})
    with pytest.raises(ValueError, match="Missing CT-RATE reference label"):
        run.check_inputs(SimpleNamespace(data=tmp_path, reference=tmp_path), split_map)


@pytest.mark.parametrize(("real", "blank", "message"), [
    ({"status": "success", "parsed_response": {"diagnosis_name": "normal"}},
     {"status": "success", "parsed_response": {"diagnosis_name": "normal"}}, "real/blank"),
    ({"status": "error", "error": "RuntimeError('OOM')"},
     {"status": "success", "parsed_response": {"diagnosis_name": "normal"}}, "execution/input"),
    ({"status": "success", "parsed_response": {"diagnosis_name": "normal"}},
     {"status": "success", "parsed_response": {"diagnosis_name": "tumor"}}, None),
])
def test_dev_gate_uses_saved_outputs_not_job_exit(tmp_path, real, blank, message):
    dev = tmp_path / "dev"
    flair = tmp_path / "flair"
    dev.mkdir()
    flair.mkdir()
    splits = {"dev": {d: ["dev-patient"] for d in run.runner.DATASETS}}
    for folder, datasets in ((dev, run.runner.DATASETS), (flair, ("ms",))):
        for d in datasets:
            tag = run.runner.DATASETS[d]["tag"]
            for suffix, record in (("processed", real), ("controls", blank)):
                (folder / f"ext_{tag}_{suffix}.jsonl").write_text(json.dumps({"output": record}) + "\n")
    if message:
        with pytest.raises(ValueError, match=message):
            run.validate_dev(dev, flair, splits)
    else:
        run.validate_dev(dev, flair, splits)
