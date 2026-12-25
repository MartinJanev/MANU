"""evaluation/create_plots.py: what reaches the professor's plots from the CSVs of evaluate_detailed.py."""
import json

import pytest

pytest.importorskip("pandas")
pytest.importorskip("seaborn")

from evaluation import create_plots  # noqa: E402

RUNS = ("hlip", "not-in-the-paper", "radsight-4b", "qwen3-vl-8b")  # not in the order of the paper's tables


def write_csv(path):
    def section(title, header, cells):
        return [f"# {title}", f"model,{header}", *(f"{run},{cells}" for run in RUNS), ""]

    path.write_text("\n".join([
        "# Model-level Metrics", "model,accuracy,macro_f1,macro_f1_abstention,weighted_f1_abstention,ece,brier,"
        "median_latency_ms,avg_input_tokens,avg_output_tokens,avg_total_tokens,avg_cost,avg_input_cost",
        *(f"{run},0.4,0.1,0.1,0.6,0.3,0.3,{'' if run == 'radsight-4b' else 6100},0,0,0,0,0" for run in RUNS), "",
        *section("Overall per-Model (diagnosis_name)", "accuracy,precision_macro,recall_macro,f1_macro,f1_macro_abstention",
                 "0.4,0.5,0.4,0.5,0.5"),
        *section("Overall per-Model (diagnosis_detailed)", "f1_macro_abstention", ""),
        *section("Overall per-Model (modality)", "f1_macro_abstention", "0.9"),
        *section("Overall per-Model (specialized_sequence)", "f1_macro_abstention", "0.0"),
        *section("Overall per-Model (plane)", "f1_macro_abstention", "0.8"),
        "# Per-Class Metrics (diagnosis_name)", "model,class,f1,recall",
        *(f"{run},{c},0.2,0.4" for run in RUNS for c in ("controls", "multiple sclerosis", "tumor")), "",
        "# Per-Subclass Metrics (diagnosis_detailed)", "model,subclass,f1", "",
        "# confusion Matrix per Model (diagnosis_name)", "not read"]) + "\n", encoding="utf-8")


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A repo root with the CSVs of three files; records in which only HLIP has a confidence for every scan."""
    (tmp_path / "results").mkdir()
    for file, datasets in (("paper", ("healthy", "brain_metastases", "ms", "ms_flair")),
                           ("paper_qna", ("healthy", "brain_metastases", "ms")),
                           ("paper_prior", ("brain_metastases", "ms"))):
        for dataset in ("all", *datasets):
            write_csv(tmp_path / "results" / f"{dataset}_{file}.csv")
    (tmp_path / "results" / "paper.jsonl").write_text("".join(json.dumps(
        {"input": {"model_requested": model, "metadata": {"class": "tumor", "dataset": dataset}},
         "output": {"status": "success", "parsed_response": {"diagnosis_confidence": confidence}}}) + "\n"
        for model, dataset, confidence in (("hlip", "ms", 0.9), ("hlip", "ms_flair", None), ("qwen3-vl-8b", "ms", None))))
    monkeypatch.setattr(create_plots, "MANU", tmp_path)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_rows_are_the_papers_models(repo):
    for table in create_plots.load_sectioned_csv("results/all_paper.csv").values():
        assert table["model"].drop_duplicates().tolist() in (["RadSight-4B", "Qwen3-VL", "HLIP (reference)"], [])


def test_the_values_of_the_plots(repo, monkeypatch):
    points, scatterplot = {}, create_plots.sns.scatterplot

    def spy(data, x, y, **options):
        points[x, y] = data[[x, y]].copy()
        return scatterplot(data=data, x=x, y=y, **options)

    monkeypatch.setattr(create_plots.sns, "scatterplot", spy)
    (repo / "results" / "plots").mkdir()
    create_plots.plot_all("results/all_paper.csv")

    assert points["macro_f1", "accuracy"]["macro_f1"].tolist() == [0.5] * 3  # the true classes, not the model-level 0.1
    assert points["accuracy", "ece"]["ece"].isna().tolist() == [True, True, False]  # a missing confidence is no ECE
    assert points["median_latency_s", "accuracy"]["median_latency_s"].isna().tolist() == [True, False, False]


def test_fields_that_a_reference_classifier_does_not_fill_have_no_score(repo, monkeypatch):
    texts, text = [], create_plots.plt.Axes.text
    monkeypatch.setattr(create_plots.plt.Axes, "text", lambda ax, x, y, s, **k: texts.append((y, x, s)) or text(ax, x, y, s, **k))
    (repo / "results" / "plots").mkdir()
    create_plots.plot_heatmaps_zero_few_shot("results/all_paper.csv")

    rows = [[s for y, _, s in sorted(texts) if y == row] for row in range(3)]
    assert rows == [["0.500", "0.900", "0.000", "0.800"]] * 2 + [["0.500", "–", "–", "–"]]


def test_every_plot_is_saved(repo):
    create_plots.main()
    saved = {p.stem for p in (repo / "results" / "plots").glob("*.png")}
    assert saved == {
        "fig1_accuracy_vs_macroF1_paper", "fig2_ece_vs_accuracy_paper", "fig3_time_vs_accuracy_paper",
        "metrics_barplot_paper", "per_class_f1_heatmap_paper",
        *(f"heatmap_tasks_ph3_{f}" for f in ("paper", "paper_qna", "paper_prior")),
        *(f"per_{d}_recall_heatmap_paper" for d in ("healthy", "brain_metastases", "ms", "ms_flair", "dataset")),
        *(f"per_{d}_recall_heatmap_paper_qna" for d in ("healthy", "brain_metastases", "ms", "dataset")),
        *(f"per_{d}_recall_heatmap_paper_prior" for d in ("brain_metastases", "ms", "dataset"))}
