import json

import pytest

from extensions.cross_modality import combined_figures as figures


@pytest.fixture
def runs(tmp_path, monkeypatch):
    stats = figures.stats
    original, extension, out = [tmp_path / name for name in ("original", "extension", "out")]
    original.mkdir()
    extension.mkdir()
    (original / "site_baseline_paper.md").write_text("| all | 92.4% |\n")
    original_groups = dict(stats.MODELS_SLICES)
    full = {d: [stats.Row("example", {"diagnosis_name": stats.TRUTH_DIAG[d]}, {}, None)]
            for d in stats.BRAIN}
    sources = {(original, key): full for key in stats.MODELS}
    splits = figures.load_splits(figures.REPO / "splits.json")
    ct = [stats.Row(patient, None, {"abnormalities": []}, None) for patient in splits["paper"]["ct_rate"]]
    sources[(extension, "ext-hulu")] = {**full, "ct_rate": ct}
    sources[(extension, "ext-hulu-flair")] = {"ms": full["ms"]}
    (extension / "ext-hulu").mkdir()
    coverage = {
        key: {"patients": len(splits["paper"][key.removesuffix("-flair")]),
              "controls": 1, "execution_errors": 0}
        for key in (*stats.BRAIN, "ct_rate", "ms-flair")
    }
    (extension / "ext-hulu/paper_coverage.json").write_text(json.dumps(coverage))
    monkeypatch.setattr(figures, "validate_dev", lambda *args: [])
    monkeypatch.setattr(figures, "verify_paper_records", lambda *args: coverage)
    monkeypatch.setattr(stats, "load_run", lambda root, name, splits: sources.get((root, name), {}))
    return sources, original, extension, out, original_groups


def test_combined_figures_uses_existing_scoring_and_restores_roster(runs, monkeypatch):
    _, original, extension, out, original_group = runs

    def inspect(root, target, splits, loaded):
        assert root == original and target == out
        grouped = figures.stats.figure_rows(root, splits, loaded)
        names = [(key, label) for _, items in grouped for key, label, _ in items]
        assert ("ext-hulu", "Hulu-Med7B (extension)") in names
        assert len(names) == len(figures.stats.MODELS) + 1

    monkeypatch.setattr(figures.stats, "write_figures", inspect)
    tables = out.parent / "tables"
    figures.render(original, extension, out, ["ext-hulu"], tables)
    for name in ("main", "metrics", "other", "strategies", "fine"):
        text = (tables / f"results_{name}.tex").read_text()
        assert ("Hulu-Med7B (ext.)" in text) == (name in {"main", "metrics", "other"})
    assert "ext-hulu" not in figures.stats.MODELS
    assert figures.stats.MODELS_SLICES == original_group
    assert not (original / "balanced_accuracy.pdf").exists()


def test_combined_figures_rejects_incomplete_paper_run(runs):
    sources, original, extension, out, _ = runs
    sources[(extension, "ext-hulu")] = {"ixi": []}
    with pytest.raises(ValueError, match="Extension records incomplete"):
        figures.render(original, extension, out, ["ext-hulu"])
    assert not out.exists()


def test_combined_figures_rejects_report_only(runs):
    _, original, extension, out, _ = runs
    with pytest.raises(ValueError, match="structured extension"):
        figures.render(original, extension, out, ["ext-neurovfm"])


@pytest.mark.parametrize("model", ["ext-radsight", "ext-sgmri", "ext-nv"])
@pytest.mark.parametrize("status", [None, "not_validated"])
def test_pending_models_cannot_enter_tables_or_rankings(runs, model, status):
    _, original, extension, out, _ = runs
    folder = extension / model
    folder.mkdir()
    receipt = json.loads((extension / "ext-hulu/paper_coverage.json").read_text())
    if status:
        receipt["dev_validation"] = {"status": status}
    (folder / "paper_coverage.json").write_text(json.dumps(receipt))
    tables = out.parent / "tables"
    with pytest.raises(ValueError, match="Pending validation"):
        figures.render(original, extension, out, ["ext-hulu", model], tables)
    assert not out.exists() and not tables.exists()


def test_legacy_receipt_requires_saved_dev_validation(runs, monkeypatch):
    _, original, extension, out, _ = runs
    monkeypatch.setattr(figures, "validate_dev", lambda *args: ["No usable dev diagnosis"])
    with pytest.raises(ValueError, match="No usable dev diagnosis"):
        figures.render(original, extension, out, ["ext-hulu"])
    assert not out.exists()


def test_validated_run_keeps_paper_errors_in_denominator(runs):
    sources, _, extension, _, _ = runs
    sources[(extension, "ext-hulu")]["ixi"] = [figures.stats.Row("example", None, {}, "error")]
    splits = figures.load_splits(figures.REPO / "splits.json")
    loaded = figures.load_extension(extension, "ext-hulu", splits)
    assert figures.stats.diagnosis(loaded.run)["recall"]["ixi"] == 0
