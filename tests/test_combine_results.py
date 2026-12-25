import json

from common.schema import build_record
from tools.combine_results import combine


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _run(results, name, tag="healthy", **metadata):
    record = build_record(name, "ixi", "full_json", 0, "IXI002.nii.gz", {"dataset": tag, **metadata}, {}, None)
    _write(results / name / "paper" / f"{name}_{tag}_processed.jsonl", [record])
    return record


def test_every_run_of_the_split_in_one_list(tmp_path):
    ours = _run(tmp_path, "m", **{"class": "normal"})
    _write(tmp_path / "m" / "paper" / "m_healthy_details.jsonl", [{"image_path": "IXI002.nii.gz", "seconds": 1.5}])
    _write(tmp_path / "m" / "paper" / "m_healthy_controls.jsonl", [ours])  # blank volume: left out
    _write(tmp_path / "m" / "dev" / "m_healthy_processed.jsonl", [ours])  # other split: left out
    _write(tmp_path / "archive" / "old" / "paper" / "old_healthy_processed.jsonl", [ours])  # archive: left out
    ext = build_record("x", "ms", "full_json", 0, "patient01", {"dataset": "multiple_sclerosis"}, {}, None,
                       latency_ms=7)
    _write(tmp_path / "handoff" / "results" / "x" / "paper" / "x_ms_processed.jsonl", [ext])

    rows = combine(tmp_path, "paper")

    assert sorted((s, m, t) for s, m, t, _ in rows) == [("", "m", "healthy"), ("", "x", "ms")]
    by_model = {m: r for _, m, _, r in rows}
    assert by_model["x"]["input"]["model_requested"] == "x"
    assert by_model["x"]["input"]["metadata"]["dataset"] == "ms"
    assert by_model["x"]["api_response"]["latency_ms"] == 7  # kept, not overwritten
    assert by_model["m"]["api_response"]["latency_ms"] == 1500  # from details "seconds"


def test_strategy_and_flair_leave_the_model_name(tmp_path):
    for name in ("lingshu-7b", "lingshu-7b-qna", "lingshu-7b-prior", "radfm-qna"):
        _run(tmp_path, name)
    for name in ("lingshu-7b-flair", "radfm-qna-flair"):
        _run(tmp_path, name, "ms")

    assert sorted((s, m, t) for s, m, t, _ in combine(tmp_path, "paper")) == [
        ("", "lingshu-7b", "healthy"), ("", "lingshu-7b", "ms_flair"),
        ("", "radfm-qna", "healthy"), ("", "radfm-qna", "ms_flair"),  # the model's own name: no run is called "radfm"
        ("_prior", "lingshu-7b", "healthy"), ("_qna", "lingshu-7b", "healthy")]


def test_true_sequence_and_plane(tmp_path):
    """The records call every brain scan T1, and some have no plane."""
    _run(tmp_path, "m", modality_subtype="T1", axial_plane=None)
    _run(tmp_path, "m", "brain_metastases", modality_subtype="T1", axial_plane="axial")
    _run(tmp_path, "m", "ct_rate", modality_subtype=None, axial_plane="axial")
    _run(tmp_path, "m-flair", "ms", modality_subtype="T1", axial_plane="axial")

    truth = {t: r["input"]["metadata"] for _, _, t, r in combine(tmp_path, "paper")}
    assert {t: (d["modality_subtype"], d["axial_plane"]) for t, d in truth.items()} == {
        "healthy": ("T1", "axial"), "brain_metastases": ("T1C+", "axial"), "ms_flair": ("FLAIR", "axial"),
        "ct_rate": (None, "axial")}
