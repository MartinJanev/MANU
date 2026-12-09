import math
import os

import nibabel as nib
import numpy as np
import pytest

from common.datasets import Scan
from common.schema import normalize_values
from common.volume import load_canonical
from models.prima import run as prima
from models.prima.run import GROUP_HEADS, NORMAL_THRESHOLD, PrimaAdapter, decide, series_files, sigmoid

pytest.importorskip("pydicom")

HEADS = ["cyst_arachnoid_cyst", "inflammatory_multiple_sclerosis", "tumor_adult_brain_metastasis",
         "tumor_adult_glioma", "tumor_adult_high_grade_glioma", "tumor_adult_low_grade_glioma",
         "tumor_adult_meningioma", "tumor_adult_lymphoma", "vascular_ischemic_lacunar_stroke"]


def _values(**overrides):
    v = {h: -3.0 for h in HEADS}
    v.update(overrides)
    return v


def test_groups_follow_the_brief():
    assert GROUP_HEADS["multiple sclerosis"] == ["inflammatory_multiple_sclerosis"]
    assert set(GROUP_HEADS["tumor"]) == {"tumor_adult_brain_metastasis", "tumor_adult_glioma",
                                         "tumor_adult_high_grade_glioma", "tumor_adult_low_grade_glioma",
                                         "tumor_adult_meningioma"}
    assert NORMAL_THRESHOLD == 0.5


def test_normal_when_every_group_head_is_below_prima_cut_off():
    values, groups = decide(_values(tumor_adult_lymphoma=4.0, vascular_ischemic_lacunar_stroke=2.0))
    assert values["diagnosis_name"] == "normal"  # heads outside the groups do not count
    assert values["diagnosis_confidence"] == pytest.approx(1 - sigmoid(-3.0))
    assert groups == pytest.approx({"tumor": sigmoid(-3.0), "multiple sclerosis": sigmoid(-3.0)})


def test_most_probable_group_wins_with_its_probability():
    values, groups = decide(_values(tumor_adult_meningioma=0.4, inflammatory_multiple_sclerosis=1.5))
    assert values == {"diagnosis_name": "multiple sclerosis", "diagnosis_confidence": pytest.approx(sigmoid(1.5))}
    values, _ = decide(_values(tumor_adult_brain_metastasis=0.0))
    assert values == {"diagnosis_name": "tumor", "diagnosis_confidence": 0.5}  # p = 0.5 is Prima's "present"


def test_only_diagnosis_fields_are_filled():
    values, _ = decide(_values())
    for dataset in ("ixi", "molab", "ms", "ct_rate"):
        filled = {k for k, v in normalize_values(dataset, values).items() if v is not None}
        assert filled == {"diagnosis_name", "diagnosis_confidence"}


def _nifti(path, shape, affine):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = (np.random.default_rng(len(path)).random(shape) * 500 + 10).astype(np.float32)
    nib.save(nib.Nifti1Image(data, affine), path)
    return data


@pytest.fixture
def ms_scan(tmp_path):
    folder = tmp_path / "raw" / "patient09"
    t1 = _nifti(str(folder / "T1W.nii.gz"), (10, 12, 6), np.diag([0.5, 0.5, 1.0, 1.0]))
    flair = _nifti(str(folder / "FLAIR.nii.gz"), (8, 9, 5), np.diag([0.6, 0.6, 1.2, 1.0]))
    scan = Scan("ms", "patient09", "patient09_T1.nii.gz", (str(folder / "T1W.nii.gz"),))
    return scan, t1, flair


def flair_scan(scan):
    """The same patient as the runner gives it under --ms-flair (common.datasets: same image_path, FLAIR file)."""
    return Scan("ms", scan.patient, scan.image_path, (scan.files[0].replace("T1W.nii.gz", "FLAIR.nii.gz"),))


def test_ms_study_is_one_series_t1_or_flair(ms_scan):
    # a second series only for MS would tell the dataset apart (job 4083 gave MS T1 + FLAIR)
    scan, _, _ = ms_scan
    assert series_files(scan) == [("T1", scan.files[0])]
    assert series_files(flair_scan(scan)) == [("FLAIR", flair_scan(scan).files[0])]


def test_every_other_dataset_is_one_series():
    for dataset, name in (("ixi", "T1"), ("molab", "T1"), ("ct_rate", "CT")):
        scan = Scan(dataset, "p", "p.nii.gz", ("/data/p.nii.gz",))
        assert series_files(scan) == [(name, "/data/p.nii.gz")]


def _read(folder):
    import SimpleITK as sitk

    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(sorted(str(p) for p in folder.glob("*.dcm")))
    return sitk.GetArrayFromImage(reader.Execute())


def test_write_study_keeps_the_file(ms_scan, tmp_path):
    pytest.importorskip("SimpleITK")
    scan, t1, flair = ms_scan
    for given, name, data in ((scan, "T1", t1), (flair_scan(scan), "FLAIR", flair)):
        study = tmp_path / name
        written = prima.write_study(given, [load_canonical(given.files[0])], str(study))
        assert [w["series"] for w in written] == [name] and os.listdir(study) == [f"1_{name}"]
        arr = _read(study / f"1_{name}")  # (k, j, i): the file's own voxels, not load_canonical's
        assert arr.shape == data.transpose(2, 1, 0).shape
        assert np.abs(arr - data.transpose(2, 1, 0)).max() < 0.02


def test_blank_control_gives_zero_series(ms_scan, tmp_path):
    pytest.importorskip("SimpleITK")
    scan, _, _ = ms_scan
    scan = flair_scan(scan)
    blank = np.zeros_like(load_canonical(scan.files[0]))
    written = prima.write_study(scan, [blank], str(tmp_path / "study"))
    assert written[0]["shape"] == [8, 9, 5]  # the FLAIR file's own shape
    assert (_read(tmp_path / "study" / "1_FLAIR") == 0).all()


def test_predict_records_all_heads(monkeypatch, ms_scan, tmp_path):
    scan, _, _ = ms_scan
    adapter = PrimaAdapter()
    adapter.workdir = str(tmp_path)
    adapter.thresholds = {h: -0.4 for h in HEADS}
    seen = {}

    def fake_infer(study_dir, output_dir):
        seen["series"] = sorted(os.listdir(study_dir))
        return {"diagnosis": _values(inflammatory_multiple_sclerosis=0.7),
                "referral": {"neurology": 0.2}, "priority": {"none": 1.0, "low": 0.0, "high": -1.0}}, {"T1": 300}

    monkeypatch.setattr(adapter, "_infer", fake_infer)
    values, details = adapter.predict(scan, [load_canonical(scan.files[0])])
    assert seen["series"] == ["1_T1"]
    assert values == {"diagnosis_name": "multiple sclerosis", "diagnosis_confidence": pytest.approx(sigmoid(0.7))}
    assert details["diagnosis_logit_minus_thresh"] == _values(inflammatory_multiple_sclerosis=0.7)
    assert details["diagnosis_p"]["inflammatory_multiple_sclerosis"] == pytest.approx(1 / (1 + math.exp(-0.7)))
    assert details["normal_threshold"] == 0.5 and details["referral"] == {"neurology": 0.2}
    assert details["diagnosis_thresh"]["cyst_arachnoid_cyst"] == -0.4


def test_pipeline_imports_prima_tools_not_manu_tools(monkeypatch, tmp_path):
    import sys

    import tools as manu_tools  # MANU's tools/ package, as /manu is on PYTHONPATH in the container

    src = tmp_path / "prima"
    (src / "tools").mkdir(parents=True)
    (src / "tools" / "__init__.py").write_text("")
    (src / "tools" / "DicomUtils.py").write_text("WHO = 'prima'\n")
    (src / "end-to-end_inference_pipeline").mkdir()
    (src / "end-to-end_inference_pipeline" / "pipeline.py").write_text(
        "from tools.DicomUtils import WHO\nclass Pipeline:\n    who = WHO\n")
    monkeypatch.setattr(prima, "PRIMA_SRC", str(src))
    monkeypatch.setattr(sys, "path", list(sys.path))
    saved = {k: v for k, v in sys.modules.items() if k == "tools" or k.startswith("tools.")}
    try:
        assert manu_tools.__file__ and "prima" not in manu_tools.__file__
        assert prima._import_pipeline().who == "prima"
    finally:
        for k in [k for k in sys.modules if k == "tools" or k.startswith("tools.")]:
            del sys.modules[k]
        sys.modules.update(saved)


def test_series_and_study_text_is_neutral():
    # Prima reads this text as input; the other models get no metadata, so nothing may point at a dataset.
    assert prima.STUDY_DESCRIPTION == "MRI BRAIN"
    assert prima.SERIES == {"ixi": "T1", "molab": "T1", "ms": "T1", "ct_rate": "CT"}


def test_a_series_prima_skips_is_an_error(monkeypatch, ms_scan, tmp_path):
    scan, _, _ = ms_scan
    adapter = PrimaAdapter()
    adapter.workdir, adapter.thresholds = str(tmp_path), {}
    # a CT-RATE volume of more than 312 slices: Prima skips it (> 5000 tokens) and answers on nothing
    monkeypatch.setattr(adapter, "_infer", lambda s, o: ({"diagnosis": _values()}, {}))
    with pytest.raises(prima.runner.PredictionError, match="skipped a series") as e:
        adapter.predict(scan, [load_canonical(scan.files[0])])
    assert e.value.details["series_tokens"] == {}


def test_series_is_sliced_along_its_shortest_axis(ms_scan, tmp_path):
    # open_ms_data's FLAIR is 192 x 512 x 512 (sagittal); along its third axis it was 512 slices, over Prima's limit
    import SimpleITK as sitk

    scan = flair_scan(ms_scan[0])
    affine = np.array([[0, 0, 1.1, -10], [0.9, 0, 0, 5], [0, 0.8, 0, 3], [0, 0, 0, 1.0]])
    flair = _nifti(scan.files[0], (4, 9, 8), affine)
    written = prima.write_study(scan, [load_canonical(scan.files[0])], str(tmp_path / "study"))
    assert [(w["shape"], w["slice_axis"]) for w in written] == [([4, 9, 8], 0)]
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(sorted(str(f) for f in (tmp_path / "study" / "1_FLAIR").glob("*.dcm")))
    img = reader.Execute()
    arr = sitk.GetArrayFromImage(img)
    assert img.GetSize()[2] == 4
    for ijk in [(0, 0, 0), (3, 8, 7), (1, 2, 3), (2, 7, 1)]:  # same voxel at the same place in the body
        x, y, z = (affine @ [*ijk, 1])[:3]
        i, j, k = img.TransformPhysicalPointToIndex((-x, -y, z))  # RAS -> LPS
        assert abs(arr[k, j, i] - flair[ijk]) < 0.02


def test_fit_slices_keeps_what_prima_accepts():
    data = np.zeros((3, 4, 150), dtype=np.float32)
    assert prima.fit_slices(data, np.eye(4))[2] is None and prima.fit_slices(data, np.eye(4))[0] is data


def test_fit_slices_resamples_a_long_series_to_312_without_moving_its_ends():
    # paper run 4096: 5 inputs over the 5000-token limit (64 tokens per 4 slices) were skipped by Prima
    affine = np.array([[0.8, 0, 0, -10], [0, 0.8, 0, 5], [0, 0, 1.25, -40], [0, 0, 0, 1.0]])
    data = np.broadcast_to(np.arange(400, dtype=np.float32), (3, 4, 400)).copy()  # value = slice index
    out, new_affine, note = prima.fit_slices(data, affine)
    assert out.shape == (3, 4, prima.MAX_SLICES) and "400 -> 312" in note
    np.testing.assert_allclose(new_affine @ [0, 0, 311, 1], affine @ [0, 0, 399, 1])  # last slice, same place
    np.testing.assert_allclose(new_affine @ [0, 0, 0, 1], affine @ [0, 0, 0, 1])
    np.testing.assert_allclose(out[0, 0, [0, 311]], [0, 399], atol=1e-4)  # linear: same values at both ends


def test_fit_slices_drops_one_of_256_slices():
    # paper run 4096: three MOLAB 3D scans stopped inside Prima's tokenizer, which finds no slice axis in 256^3
    data = np.zeros((3, 4, 256), dtype=np.float32)
    out, new_affine, note = prima.fit_slices(data, np.eye(4))
    assert out.shape == (3, 4, 255) and (new_affine == np.eye(4)).all() and "256" in note
