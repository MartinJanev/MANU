"""evaluation/detailed_tex.py: cells of evaluate_detailed.py's CSVs, never a new score."""
import json

import pytest

from evaluation import detailed_tex

CI = "0.537222 (0.509982 - 0.581050)"


def write_csv(path, model, sequence="0.111", accuracy="0.537", ci=CI):
    path.write_text("\n".join([
        "# Model-level Metrics", "model,json_valid_pct,median_latency_ms,uncertainty", f"{model},100.00,9500.00,9.333", "",
        "# Overall per-Model (diagnosis_name)",
        "model,accuracy,accuracy_ci,precision_macro,f1_macro_ci,f1_weighted_ci,auc,brier,ece",
        f"{model},{accuracy},{ci},0.517256,{ci},{ci},0.692273,0.235289,0.225333", "",
        "# Overall per-Model (modality)", "model,accuracy", f"{model},1.000000", "",
        "# Overall per-Model (specialized_sequence)", "model,accuracy", f"{model},{sequence}", "",
        "# Overall per-Model (plane)", "model,accuracy", f"{model},0.971429", "",
        "# Per-Class Metrics (diagnosis_name)", "model,class,precision,recall,f1",
        *(f"{model},{c},0.5,0.25,0.333" for c in detailed_tex.CLASSES), "", "# Detailed Results"]) + "\n", encoding="utf-8")


@pytest.fixture
def results(tmp_path):
    for dataset, sequence in (("all", "0.111"), ("healthy", "0.750"), ("brain_metastases", "0.250"), ("ms", "0.500")):
        write_csv(tmp_path / f"{dataset}_paper.csv", "clinfusion-8b", sequence)
    write_csv(tmp_path / "ms_flair_paper.csv", "clinfusion-8b", "0.125", accuracy="0.133")
    write_csv(tmp_path / "all_paper_qna.csv", "lingshu-7b")
    return tmp_path


def write_records(results, *confidences):
    (results / "paper.jsonl").write_text("".join(json.dumps(
        {"input": {"model_requested": "clinfusion-8b", "metadata": {"class": "tumor"}},
         "output": {"status": "success", "parsed_response": {"diagnosis_confidence": c}}}) + "\n" for c in confidences))


def row(table, name):
    return next(line for line in table.splitlines() if line.startswith(name + " &"))


def test_tables_copy_the_csv_cells(results):
    write_records(results, 0.9, 0.8)
    t = detailed_tex.tables(results)
    assert row(t["main"], "ClinFusion-8B") == ("ClinFusion-8B & 53.7 [51.0, 58.1] & 51.7 & 53.7 [51.0, 58.1] & "
                                               "53.7 [51.0, 58.1] & 9.3 \\\\")
    assert row(t["reliability"], "ClinFusion-8B").endswith("100.0 & 9.5 & 0.225 & 0.235 & 0.692 \\\\")
    assert "\\TBD" in row(t["main"], "NV-Reason-CT")  # not scored by the script yet
    assert "evaluation/stats.py" not in "".join(t.values())


def test_every_dataset_from_its_own_file(results):
    write_records(results, 0.9)
    t = detailed_tex.tables(results)
    assert row(t["fields"], "ClinFusion-8B") == "ClinFusion-8B & 100.0 & 97.1 & 75.0 & 25.0 & 50.0 & 12.5 \\\\"
    assert row(t["classes"], "ClinFusion-8B").endswith("& 33.3 & 13.3 \\\\")  # the last cell is the FLAIR recall


def test_strategies_compare_the_same_model_in_two_files(results):
    write_records(results, 0.9)
    write_csv(results / "all_paper.csv", "lingshu-7b")
    write_csv(results / "all_paper_qna.csv", "lingshu-7b", ci="0.400000 (0.300000 - 0.500000)")
    assert row(detailed_tex.tables(results)["strategies"], "Lingshu") == (
        "Lingshu & 53.7 [51.0, 58.1] & 40.0 [30.0, 50.0] & 53.7 [51.0, 58.1] & 40.0 [30.0, 50.0] \\\\")


def test_no_calibration_when_a_confidence_is_missing(results):
    write_records(results, 0.9, None)
    assert row(detailed_tex.tables(results)["reliability"], "ClinFusion-8B").endswith("& -- & -- & -- \\\\")
