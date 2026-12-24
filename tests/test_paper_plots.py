"""evaluation/paper_plots.py: which cells of evaluate_detailed.py's CSVs are plotted, and which are left out."""
import json

import pytest

pytest.importorskip("pandas")
pytest.importorskip("seaborn")

from evaluation import paper_plots  # noqa: E402

RUNS = ("hlip", "qwen3-vl-8b", "qwen3-vl-8b-flair", "qwen3-vl-8b-qna")  # not in the order of the paper's tables


def write_csv(path, sequence):
    def section(title, header, cells):
        return [f"# {title}", f"model,{header}", *(f"{run},{cells}" for run in RUNS), ""]

    path.write_text("\n".join([
        *section("Model-level Metrics", "macro_f1,median_latency_ms", "0.1,6100"),
        *section("Overall per-Model (diagnosis_name)", "accuracy,f1_macro,f1_weighted,ece", "0.4,0.5,0.6,0.3"),
        *section("Overall per-Model (modality)", "accuracy", "1.0"),
        *section("Overall per-Model (specialized_sequence)", "accuracy", sequence),
        *section("Overall per-Model (plane)", "accuracy", "0.9"),
        "# Per-Class Metrics (diagnosis_name)", "model,class,f1",
        *(f"{run},{c},0.2" for run in RUNS for c in ("controls", "multiple sclerosis", "tumor")), "",
        *section("Per-Plane Metrics (axial_plane vs plane)", "lines,support", "axial,225"),
        "# confusion Matrix per Model (diagnosis_name)", "not read"]) + "\n", encoding="utf-8")


@pytest.fixture
def results(tmp_path):
    for dataset, sequence in (("all", "0.111"), ("healthy", "0.75"), ("brain_metastases", "0.0"), ("ms", "0.5")):
        write_csv(tmp_path / f"all_paper_eval_{dataset}.csv", sequence)
    (tmp_path / "all_paper.jsonl").write_text("".join(json.dumps(
        {"input": {"model_requested": model, "metadata": {"class": "tumor"}},
         "output": {"status": "success", "parsed_response": {"diagnosis_confidence": confidence}}}) + "\n"
        for model, confidence in (("hlip", 0.9), ("qwen3-vl-8b", None))))
    return tmp_path


def test_summary_has_only_the_papers_models_and_metrics(results):
    table = paper_plots.summary_table(results)
    assert list(table.index) == ["qwen3-vl-8b", "hlip"]  # no -flair or -qna run, the tables' order
    assert table["Macro-F1"].tolist() == [50, 50]  # over the true classes, not the model-level 0.1
    assert table["ece"].isna().tolist() == [True, False]  # a missing confidence is not a calibration


def test_tasks_leave_out_what_is_not_scored(results):
    table = paper_plots.task_table(results)
    assert table.loc["qwen3-vl-8b", ["Sequence (IXI)", "Sequence (MS T1)"]].tolist() == [75, 50]  # never the pooled 11.1
    assert table.loc["hlip"].isna().tolist() == [False, True, True, True, True]  # it fills only the diagnosis


def test_every_plot_is_written(results, tmp_path, monkeypatch):
    out = tmp_path / "plots"
    monkeypatch.setattr("sys.argv", ["paper_plots.py", "--results", str(results), "--out", str(out)])
    paper_plots.main()
    assert len(list(out.glob("*.pdf"))) == len(list(out.glob("*.png"))) == 8
