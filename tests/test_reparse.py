import json

from common.schema import build_record
from tools.reparse import reparse

MODEL = "healthgpt-pro-27b"
META = {"dataset": "brain_metastases", "class": "tumor"}
RAW = '{\n  "modality": "MRI",\n  "diagnosis_name": "tumor"\n}'


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_truncated_think_rows_are_rescored(tmp_path):
    out = tmp_path / MODEL / "eval"
    out.mkdir(parents=True)
    (out / "run_info.json").write_text(json.dumps({"model": MODEL, "mode": "full_json", "started": "t"}))
    record = build_record(MODEL, "molab", "full_json", 0, "010020N__a_img.nii", META, {}, None)  # all values null
    _write(out / f"{MODEL}_brain_metastases_processed.jsonl", [record])
    _write(out / f"{MODEL}_brain_metastases_details.jsonl", [{
        "image_path": "010020N__a_img.nii", "error": None,
        "details": {"raw_values": {}, "raw": RAW, "problems": ["truncated_think"]}}])

    backup = reparse(tmp_path, MODEL, "eval")

    row = json.loads((out / f"{MODEL}_brain_metastases_processed.jsonl").read_text())
    assert row["output"]["parsed_response"]["diagnosis_name"] == "tumor"
    assert row["input"]["metadata"] == META and row["timestamp"] == record["timestamp"]
    detail = json.loads((out / f"{MODEL}_brain_metastases_details.jsonl").read_text())
    assert detail["details"]["problems"] == [] and detail["details"]["raw_values"]["diagnosis_name"] == "tumor"
    assert "truncated_think" in (backup / f"{MODEL}_brain_metastases_details.jsonl").read_text()
    assert json.loads((out / "run_info.json").read_text())["reparsed"]


def test_values_only_normalizes_saved_raw_values_of_any_model(tmp_path):
    model = "lingshu-7b-flair"
    out = tmp_path / model / "paper"
    out.mkdir(parents=True)
    (out / "run_info.json").write_text(json.dumps({"model": model, "mode": "full_json", "started": "t"}))
    meta = {"dataset": "ms", "class": "multiple_sclerosis"}
    ok = build_record(model, "ms", "full_json", 0, "patient01_T1.nii.gz", meta, {"diagnosis_name": None}, None)
    failed = build_record(model, "ms", "full_json", 1, "patient02_T1.nii.gz", meta, {}, "PredictionError: x")
    _write(out / f"{model}_ms_processed.jsonl", [ok, failed])
    _write(out / f"{model}_ms_details.jsonl", [
        {"image_path": "patient01_T1.nii.gz", "error": None,
         "details": {"raw_values": {"diagnosis_name": "multiple_sclerosis"}, "raw": "not parsed again"}},
        {"image_path": "patient02_T1.nii.gz", "error": "PredictionError: x", "details": {"raw": "..."}}])

    reparse(tmp_path, model, "paper", values_only=True)

    rows = [json.loads(line) for line in (out / f"{model}_ms_processed.jsonl").read_text().splitlines()]
    assert rows[0]["output"]["parsed_response"]["diagnosis_name"] == "multiple sclerosis"
    assert rows[0]["timestamp"] == ok["timestamp"]
    assert rows[1] == failed  # an error row is left as it was
    assert json.loads((out / "run_info.json").read_text())["reparsed"][0]["values_only"] is True
