import json
import sys
import types
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from common import runner
from common.runner import run
from evaluation.check_schema import key_paths

REPO = Path(__file__).resolve().parent.parent
REFERENCE = str(REPO / "reference")
SPLITS = {"dev": {"ixi": ["IXI002"], "molab": ["010005N"], "ms": ["patient05"]}}
FILES = [
    "ixi/T1/IXI002-Guys-0828-T1.nii.gz",
    "ixi/T1/IXI012-HH-1211-T1.nii.gz",
    "molab/nifti/10005_19010618_eTRA-3D-T1Gd_img.nii",
    "molab/nifti/10005_19011011_eTRA-3D-T1Gd_img.nii",
    "open_ms_data/cross_sectional/raw/patient05/T1W.nii.gz",
    "open_ms_data/cross_sectional/raw/patient05/FLAIR.nii.gz",
]


class FakeAdapter:
    name = "fake"
    model_id = "fake/model"
    mode = "full_json"

    def __init__(self):
        self.loads = 0
        self.seen = []  # (image_path, volumes)

    def load(self):
        self.loads += 1

    def predict(self, scan, volumes):
        self.seen.append((scan.image_path, volumes))
        if scan.patient == "IXI002":
            raise RuntimeError("boom")
        return {"modality": "MRI", "diagnosis_name": "tumor"}, {"raw": "x"}


class FlakyAdapter(FakeAdapter):
    """Fails on the scans whose image_path is in `fail` (blank controls included, by their BLANK__ path)."""

    def __init__(self, fail=()):
        super().__init__()
        self.fail = set(fail)

    def predict(self, scan, volumes):
        self.seen.append((scan.image_path, volumes))
        if scan.image_path in self.fail or ("BLANK" in self.fail and scan.image_path.startswith("BLANK__")):
            raise RuntimeError("boom")
        return {"modality": "MRI", "diagnosis_name": "tumor"}, {"raw": "x"}


@pytest.fixture
def tmp(tmp_path):
    data = tmp_path / "data"
    rng = np.random.default_rng(0)
    for rel in FILES:
        p = data / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(rng.random((4, 4, 4)).astype(np.float32) + 1, np.eye(4)), str(p))
    return {"data": str(data), "results": str(tmp_path / "results")}


def go(tmp, adapter=None, **kw):
    adapter = adapter or FakeAdapter()
    args = dict(split="dev", datasets=["ixi", "molab", "ms"], data_dir=tmp["data"], reference_dir=REFERENCE,
                results_dir=tmp["results"], splits=SPLITS)
    args.update(kw)
    return adapter, run(adapter, **args)


def rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_dev_run_writes_one_record_per_scan(tmp):
    _, out = go(tmp)
    assert out == Path(tmp["results"]) / "fake" / "dev"
    ixi = rows(out / "fake_healthy_processed.jsonl")
    molab = rows(out / "fake_brain_metastases_processed.jsonl")
    ms = rows(out / "fake_ms_processed.jsonl")
    assert (len(ixi), len(molab), len(ms)) == (1, 2, 1)
    assert [r["processing"]["row_index"] for r in molab] == [0, 1]
    assert all(r["input"]["metadata"]["primary_origin"] == "breast" for r in molab)
    assert molab[0]["output"]["parsed_response"]["modality"] == "MRI"
    ref = rows(REPO / "reference" / "radfm_brain_metastases_processed.jsonl")
    ok_ref = [r for r in ref if r["output"]["status"] != "error"][0]
    assert key_paths(molab[0]) - {"api_response.latency_ms"} == key_paths(ok_ref)  # latency_ms: ours only
    assert isinstance(molab[0]["api_response"]["latency_ms"], int)
    assert len(rows(out / "fake_ms_details.jsonl")) == 1


def test_error_scan_is_recorded_and_run_continues(tmp):
    _, out = go(tmp)
    (ixi,) = rows(out / "fake_healthy_processed.jsonl")
    assert ixi["output"]["status"] == "error" and "boom" in ixi["output"]["error"]
    assert all(r["output"]["status"] == "success" for r in rows(out / "fake_ms_processed.jsonl"))
    assert "boom" in rows(out / "fake_healthy_details.jsonl")[0]["error"]


def test_resume_skips_done(tmp):
    adapter, out = go(tmp, FlakyAdapter())
    n = len(adapter.seen)
    go(tmp, adapter)
    assert len(adapter.seen) == n and adapter.loads == 1
    for f in out.glob("*_processed.jsonl"):
        paths = [r["input"]["image_path"] for r in rows(f)]
        assert len(paths) == len(set(paths))


def test_controls_written_once(tmp):
    adapter, out = go(tmp, FlakyAdapter(), controls=True)
    adapter2, _ = go(tmp, FlakyAdapter(), controls=True)  # all real scans done: only controls would be missing -> none
    assert adapter2.seen == [] and adapter2.loads == 0
    for tag in ("healthy", "brain_metastases", "ms"):
        (rec,) = rows(out / f"fake_{tag}_controls.jsonl")
        assert rec["input"]["image_path"].startswith("BLANK__")
        assert rec["processing"]["row_index"] == -1
    blanks = [(p, v) for p, v in adapter.seen if p.startswith("BLANK__")]
    assert len(blanks) == 3
    assert all(not v.any() and v.shape == (4, 4, 4) for _, vols in blanks for v in vols)


def test_controls_added_after_a_run_without_them(tmp):
    go(tmp, FlakyAdapter())
    adapter, out = go(tmp, FlakyAdapter(), controls=True)
    assert adapter.loads == 1
    assert [p for p, _ in adapter.seen if not p.startswith("BLANK__")] == []
    assert len(rows(out / "fake_ms_controls.jsonl")) == 1


def test_ms_flair_name_suffix(tmp):
    adapter, out = go(tmp, datasets=["ms"], ms_flair=True)
    assert out == Path(tmp["results"]) / "fake-flair" / "dev"
    rec = rows(out / "fake-flair_ms_processed.jsonl")[0]
    assert rec["api_response"]["model"] == "fake-flair"


@pytest.mark.parametrize("datasets", [["ixi", "molab", "ms"], ["ixi", "ms"], ["ms", "ms"], []])
def test_ms_flair_needs_exactly_ms(tmp, datasets):
    with pytest.raises(ValueError, match="--ms-flair"):
        go(tmp, datasets=datasets, ms_flair=True)
    assert not Path(tmp["results"]).exists()


def test_main_rejects_ms_flair_with_other_datasets(tmp, monkeypatch, capsys):
    monkeypatch.setattr(runner, "run", lambda adapter, **kw: pytest.fail("run must not be called"))
    monkeypatch.setattr(runner, "load_splits", lambda p: SPLITS)
    for argv in (["--split", "dev", "--ms-flair"], ["--split", "dev", "--datasets", "ixi,ms", "--ms-flair"]):
        with pytest.raises(SystemExit):
            runner.main(FakeAdapter(), argv)
        assert "--ms-flair" in capsys.readouterr().err


def test_run_info(tmp):
    _, out = go(tmp)
    info = json.loads((out / "run_info.json").read_text())
    assert (info["model"], info["split"], info["mode"]) == ("fake", "dev", "full_json")
    assert info["model_id"] == "fake/model" and info["ms_flair"] is False
    assert "numpy" in info["versions"] and "started" in info and "git_commit" in info


def test_limit(tmp):
    _, out = go(tmp, limit=1)
    for tag in ("healthy", "brain_metastases", "ms"):
        assert len(rows(out / f"fake_{tag}_processed.jsonl")) == 1


def test_main_parses_arguments(tmp, monkeypatch):
    seen = {}
    monkeypatch.setattr(runner, "run", lambda adapter, **kw: seen.update(kw))
    monkeypatch.setattr(runner, "load_splits", lambda p: SPLITS)
    runner.main(FakeAdapter(), ["--split", "dev", "--datasets", "ixi,molab,ms", "--limit", "2", "--controls"])
    assert seen["split"] == "dev" and seen["limit"] == 2 and seen["controls"] and not seen["ms_flair"]
    assert seen["datasets"] == ["ixi", "molab", "ms"] and seen["data_dir"] == "/data"
    runner.main(FakeAdapter(), ["--split", "dev", "--datasets", "ms", "--ms-flair"])
    assert seen["ms_flair"] and seen["datasets"] == ["ms"]


class OddAdapter(FakeAdapter):
    def __init__(self, result):
        super().__init__()
        self.result = result

    def predict(self, scan, volumes):
        return self.result


@pytest.mark.parametrize("result", [(None, {}), ("not a dict", {}), ([1, 2], {})])
def test_non_dict_raw_values_become_error_records(tmp, result):
    _, out = go(tmp, OddAdapter(result))
    for name, n in (("healthy", 1), ("brain_metastases", 2), ("ms", 1)):
        recs = rows(out / f"fake_{name}_processed.jsonl")
        assert len(recs) == n
        assert all(r["output"]["error"] for r in recs)
    details = rows(out / "fake_brain_metastases_details.jsonl")
    assert len(details) == 2 and all(d["error"] for d in details)


def test_non_json_serialisable_details_still_written(tmp):
    adapter, out = go(tmp, OddAdapter(({"modality": "MRI"}, {"arr": np.zeros(2), "obj": object()})))
    recs = rows(out / "fake_healthy_processed.jsonl")
    assert len(recs) == 1 and not recs[0]["output"]["error"]
    details = rows(out / "fake_healthy_details.jsonl")
    assert len(details) == 1
    assert "array" in details[0]["details"]["arr"]


# ---------------------------------------------------------------------------
# Resume: error rows are retried, a truncated last line is dropped
# ---------------------------------------------------------------------------
def test_error_rows_are_retried_and_replaced(tmp):
    _, out = go(tmp)  # FakeAdapter fails on IXI002
    assert rows(out / "fake_healthy_processed.jsonl")[0]["output"]["status"] == "error"
    adapter, _ = go(tmp, FlakyAdapter())
    assert [p for p, _ in adapter.seen] == ["IXI002-Guys-0828-T1.nii.gz"]  # only the error row is redone
    (ixi,) = rows(out / "fake_healthy_processed.jsonl")
    assert ixi["output"]["status"] == "success" and ixi["output"]["error"] is None
    (detail,) = rows(out / "fake_healthy_details.jsonl")
    assert detail["error"] is None
    assert not list(out.glob("*.tmp"))


def test_row_index_continues_after_a_retry(tmp):
    first = "010005N__010005_19010618_eTRA-3D-T1Gd_img.nii"
    _, out = go(tmp, FlakyAdapter(fail=[first]))
    assert [(r["input"]["image_path"] == first, r["processing"]["row_index"])
            for r in rows(out / "fake_brain_metastases_processed.jsonl")] == [(True, 0), (False, 1)]
    go(tmp, FlakyAdapter())
    molab = rows(out / "fake_brain_metastases_processed.jsonl")
    assert [r["processing"]["row_index"] for r in molab] == [1, 2]
    assert molab[1]["input"]["image_path"] == first
    assert all(r["output"]["status"] == "success" for r in molab)
    assert len(rows(out / "fake_brain_metastases_details.jsonl")) == 2


def test_failed_blank_control_is_retried(tmp):
    _, out = go(tmp, FlakyAdapter(fail=["BLANK"]), controls=True)
    assert rows(out / "fake_ms_controls.jsonl")[0]["output"]["status"] == "error"
    adapter, _ = go(tmp, FlakyAdapter(), controls=True)
    assert adapter.loads == 1
    assert sorted(p for p, _ in adapter.seen) == sorted(
        ["BLANK__IXI002-Guys-0828-T1.nii.gz", "BLANK__010005N__010005_19010618_eTRA-3D-T1Gd_img.nii",
         "BLANK__patient05_T1.nii.gz"])
    for tag in ("healthy", "brain_metastases", "ms"):
        (control,) = rows(out / f"fake_{tag}_controls.jsonl")
        assert control["output"]["status"] == "success"
        assert not [d for d in rows(out / f"fake_{tag}_details.jsonl") if d["error"]]


def test_truncated_last_line_is_dropped_and_its_scan_redone(tmp):
    _, out = go(tmp, FlakyAdapter())
    path = out / "fake_brain_metastases_processed.jsonl"
    text = path.read_text(encoding="utf-8")
    last = text.splitlines()[-1]
    path.write_text(text[:len(text) - len(last) // 2 - 1], encoding="utf-8")  # a write cut off mid-line
    details = out / "fake_brain_metastases_details.jsonl"
    details.write_text(details.read_text(encoding="utf-8") + '{"image_path": "x", "sec', encoding="utf-8")
    adapter, _ = go(tmp, FlakyAdapter())
    assert len(adapter.seen) == 1
    molab = rows(path)  # every line parses
    assert len(molab) == 2 and len({r["input"]["image_path"] for r in molab}) == 2
    assert [r["processing"]["row_index"] for r in molab] == [0, 1]
    assert len(rows(details)) == 3  # both originals and the redone scan; the cut line is gone


def test_unparseable_line_inside_a_file_still_raises(tmp):
    _, out = go(tmp, FlakyAdapter())
    path = out / "fake_brain_metastases_processed.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("not json\n" + "\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        go(tmp, FlakyAdapter())


# ---------------------------------------------------------------------------
# Peak VRAM per scan (torch faked: the test venv has none)
# ---------------------------------------------------------------------------
class FakeCuda:
    def __init__(self, peak=3.46 * 2**30, fail=False):
        self.peak, self.fail, self.resets = peak, fail, 0

    def is_available(self):
        return True

    def reset_peak_memory_stats(self):
        self.resets += 1

    def max_memory_allocated(self):
        if self.fail:
            raise RuntimeError("no CUDA context")
        return int(self.peak)

    def empty_cache(self):
        pass


def test_peak_vram_in_details(tmp, monkeypatch):
    cuda = FakeCuda()
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    _, out = go(tmp, controls=True)  # FakeAdapter: IXI002 fails, the rest succeed
    details = [d for f in sorted(out.glob("*_details.jsonl")) for d in rows(f)]
    assert len(details) == 7 and cuda.resets == 7  # 4 scans + 3 controls
    assert all(d["peak_vram_gb"] == 3.5 for d in details)


def test_peak_vram_none_without_torch_or_on_failure(tmp, monkeypatch):
    _, out = go(tmp)
    assert all(d["peak_vram_gb"] is None for d in rows(out / "fake_ms_details.jsonl"))
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=FakeCuda(fail=True)))
    _, out = go(tmp, FlakyAdapter(), datasets=["ms"], split="dev", results_dir=tmp["results"] + "2")
    (detail,) = rows(out / "fake_ms_details.jsonl")
    assert detail["peak_vram_gb"] is None and detail["error"] is None


# --- fresh runs and run_info history -------------------------------------------------------------------------

def test_fresh_archives_previous_results_and_runs_everything_again(tmp):
    first, out = go(tmp, FlakyAdapter(), controls=True)
    old = {f.name: f.read_text() for f in out.iterdir()}
    started = json.loads((out / "run_info.json").read_text())["started"]
    second, out2 = go(tmp, FlakyAdapter(), controls=True, fresh=True)
    assert out2 == out
    assert sorted(p for p, _ in second.seen) == sorted(p for p, _ in first.seen)  # nothing skipped
    archived = list((Path(tmp["results"]) / "archive" / "fake").iterdir())
    assert [a.name for a in archived] == ["dev_" + started[:19].replace(":", "-")]
    assert {f.name: f.read_text() for f in archived[0].iterdir()} == old
    assert json.loads((out / "run_info.json").read_text())["started"] != started


def test_fresh_twice_keeps_both_archives(tmp):
    go(tmp, FlakyAdapter())
    go(tmp, FlakyAdapter(), fresh=True)
    go(tmp, FlakyAdapter(), fresh=True)
    assert len(list((Path(tmp["results"]) / "archive" / "fake").iterdir())) == 2


def test_fresh_without_previous_results_is_a_plain_run(tmp):
    adapter, out = go(tmp, FlakyAdapter(), fresh=True)
    assert len(adapter.seen) == 4
    assert not (Path(tmp["results"]) / "archive").exists()


def test_resume_keeps_the_first_run_info_and_logs_the_resume(tmp, monkeypatch, capsys):
    monkeypatch.setenv("MANU_GIT_COMMIT", "aaaaaaa")
    _, out = go(tmp, FlakyAdapter())
    first = json.loads((out / "run_info.json").read_text())
    monkeypatch.setenv("MANU_GIT_COMMIT", "bbbbbbb")
    capsys.readouterr()
    go(tmp, FlakyAdapter())
    info = json.loads((out / "run_info.json").read_text())
    assert info["started"] == first["started"] and info["git_commit"] == "aaaaaaa"
    assert [r["git_commit"] for r in info["resumed"]] == ["bbbbbbb"]
    printed = capsys.readouterr().out
    assert "--fresh" in printed and "aaaaaaa" in printed and "Nothing to run" in printed


def test_main_passes_fresh(tmp, monkeypatch):
    seen = {}
    monkeypatch.setattr(runner, "run", lambda adapter, **kw: seen.update(kw))
    monkeypatch.setattr(runner, "load_splits", lambda p: SPLITS)
    runner.main(FakeAdapter(), ["--split", "dev"])
    assert seen["fresh"] is False
    runner.main(FakeAdapter(), ["--split", "dev", "--fresh"])
    assert seen["fresh"] is True


def test_run_info_of_a_run_that_recorded_nothing_is_replaced(tmp):
    out = Path(tmp["results"]) / "fake" / "dev"
    out.mkdir(parents=True)
    (out / "run_info.json").write_text(json.dumps({"started": "2026-01-01T00:00:00", "git_commit": "old"}))
    go(tmp, FlakyAdapter())
    info = json.loads((out / "run_info.json").read_text())
    assert info["started"] != "2026-01-01T00:00:00" and "resumed" not in info


class UnparsableAdapter(FakeAdapter):
    """Answers, but without usable values: raises PredictionError with the raw text in its details."""

    def predict(self, scan, volumes):
        self.seen.append((scan.image_path, volumes))
        raise runner.PredictionError("no JSON in the answer", {"raw": "I cannot tell.", "problems": ["no_json"]})


def test_prediction_error_is_an_error_record_with_details(tmp):
    _, out = go(tmp, UnparsableAdapter(), datasets=["ixi"])
    (rec,) = rows(out / "fake_healthy_processed.jsonl")
    assert rec["output"]["status"] == "error"
    assert rec["output"]["parsed_response"] is None
    assert rec["output"]["error"] == "PredictionError: no JSON in the answer"
    (detail,) = rows(out / "fake_healthy_details.jsonl")
    assert detail["error"] == rec["output"]["error"]
    assert detail["details"]["raw"] == "I cannot tell."
    assert detail["details"]["problems"] == ["no_json"]
    assert detail["details"]["raw_values"] == {}
