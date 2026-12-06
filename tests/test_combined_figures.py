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
    sources[(extension, "ext-hulu")] = full
    splits = figures.load_splits(figures.REPO / "splits.json")
    (extension / "ext-hulu").mkdir()
    (extension / "ext-hulu/paper_coverage.json").write_text(json.dumps({
        key: {"patients": len(splits["paper"][key.removesuffix("-flair")]),
              "controls": 1, "execution_errors": 0}
        for key in (*stats.BRAIN, "ct_rate", "ms-flair")
    }))
    monkeypatch.setattr(stats, "load_run", lambda root, name, splits: sources.get((root, name), {}))
    return sources, original, extension, out, original_groups


def test_combined_figures_uses_existing_scoring_and_restores_roster(runs, monkeypatch):
    _, original, extension, out, original_group = runs

    def inspect(root, target, splits):
        assert root == original and target == out
        grouped = figures.stats.figure_rows(root, splits)
        names = [(key, label) for _, items in grouped for key, label, _ in items]
        assert ("ext-hulu", "Hulu-Med7B (extension)") in names
        assert len(names) == len(figures.stats.MODELS) + 1

    monkeypatch.setattr(figures.stats, "write_figures", inspect)
    figures.render(original, extension, out, ["ext-hulu"])
    assert figures.stats.MODELS_SLICES == original_group
    assert not (original / "balanced_accuracy.pdf").exists()


def test_combined_figures_rejects_incomplete_paper_run(runs):
    sources, original, extension, out, _ = runs
    sources[(extension, "ext-hulu")] = {"ixi": []}
    with pytest.raises(ValueError, match="Extension brain cohorts incomplete"):
        figures.render(original, extension, out, ["ext-hulu"])
    assert not out.exists()


def test_combined_figures_rejects_report_only(runs):
    _, original, extension, out, _ = runs
    with pytest.raises(ValueError, match="structured extension"):
        figures.render(original, extension, out, ["ext-neurovfm"])


def test_combined_figures_rejects_technical_failure_in_complete_run(runs):
    _, original, extension, out, _ = runs
    path = extension / "ext-hulu/paper_coverage.json"
    receipt = json.loads(path.read_text())
    receipt["ms-flair"]["execution_errors"] = 1
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="technically failed condition"):
        figures.render(original, extension, out, ["ext-hulu"])
    assert not out.exists()
