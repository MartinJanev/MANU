import json

from common.schema import build_record
from tools.combine_results import combine


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_every_run_of_the_split_in_one_list(tmp_path):
    ours = build_record("m", "ixi", "full_json", 0, "IXI002.nii.gz", {"dataset": "healthy", "class": "normal"}, {}, None)
    _write(tmp_path / "m" / "paper" / "m_healthy_processed.jsonl", [ours])
    _write(tmp_path / "m" / "paper" / "m_healthy_details.jsonl", [{"image_path": "IXI002.nii.gz", "seconds": 1.5}])
    _write(tmp_path / "m" / "paper" / "m_healthy_controls.jsonl", [ours])  # blank volume: left out
    _write(tmp_path / "m" / "dev" / "m_healthy_processed.jsonl", [ours])  # other split: left out
    _write(tmp_path / "archive" / "old" / "paper" / "old_healthy_processed.jsonl", [ours])  # archive: left out
    ext = build_record("x", "ms", "full_json", 0, "patient01", {"dataset": "multiple_sclerosis"}, {}, None,
                       latency_ms=7)
    _write(tmp_path / "handoff" / "results" / "x-flair" / "paper" / "x-flair_ms_processed.jsonl", [ext])

    rows = combine(tmp_path, "paper")

    assert sorted((m, t) for m, t, _ in rows) == [("m", "healthy"), ("x-flair", "ms")]
    by_model = {m: r for m, _, r in rows}
    assert by_model["x-flair"]["input"]["model_requested"] == "x-flair"
    assert by_model["x-flair"]["input"]["metadata"]["dataset"] == "ms"
    assert by_model["x-flair"]["api_response"]["latency_ms"] == 7  # kept, not overwritten
    assert by_model["m"]["api_response"]["latency_ms"] == 1500  # from details "seconds"
