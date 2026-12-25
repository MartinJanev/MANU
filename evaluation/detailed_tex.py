#!/usr/bin/env python3
"""The output of evaluation/evaluate_detailed.py as LaTeX, for the version of the paper built on the professor's scripts
(paper/detailed/).

Computes no score: the tables are cells of results/<dataset>_paper.csv and results/all_paper{,_qna}.csv, the figures are
copies of the confusion matrices in results/confusion_matrix/. Run evaluate_detailed.py first when results/paper.jsonl
changed. The plots come from evaluation/create_plots.py.

Not taken from the CSVs, because it would mislead: the calibration of a model without a confidence for every scan (a
missing confidence is scored as 0).

Usage:  python3 -I evaluation/detailed_tex.py [--results results] [--out paper/detailed]      (needs numpy)
"""
import argparse
import csv
import re
import shutil
import sys
from pathlib import Path

MANU = Path(__file__).resolve().parent.parent
if str(MANU) not in sys.path:  # the script runs with -I
    sys.path.insert(0, str(MANU))

from evaluation.evaluate import _read_jsonl  # noqa: E402
from evaluation.stats import (  # noqa: E402
    DAGGER_NOTE, MODELS, MODELS_3D, MODELS_REFERENCE, MODELS_SLICES, MODELS_SLICES_OWN, TBD, grouped, latex)

STEM = "paper"
CLASSES = {"controls": "Healthy controls", "tumor": "Metastases", "multiple sclerosis": "MS (T1)"}


def section(path, title):
    """The rows (dicts) of the CSV section "# <title>"; it ends at the next empty line."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    start = lines.index(f"# {title}") + 1
    end = lines.index("", start)
    return list(csv.DictReader(lines[start:end]))


def by_model(path, title):
    return {row["model"]: row for row in section(path, title)}


def pc(value):
    return f"{100 * float(value):.1f}"


def pc_ci(cell):
    """'0.537222 (0.509982 - 0.581050)' -> '53.7 [51.0, 58.1]'"""
    value, low, high = re.fullmatch(r"([\d.]+) \(([\d.]+) - ([\d.]+)\)", cell).groups()
    return f"{pc(value)} [{pc(low)}, {pc(high)}]"


def with_confidence(jsonl):
    """Models whose every scored brain record has a diagnosis confidence (MS FLAIR is scored apart)."""
    missing, seen = set(), set()
    for r in _read_jsonl(jsonl):
        truth = r["input"]["metadata"]
        if r["output"].get("status") != "success" or truth.get("class") is None or truth.get("dataset") == "ms_flair":
            continue
        model = r["input"]["model_requested"]
        seen.add(model)
        if (r["output"].get("parsed_response") or {}).get("diagnosis_confidence") is None:
            missing.add(model)
    return seen - missing


def tables(results):
    """name -> LaTeX"""
    every, qna = (Path(results) / f"all_{STEM}{strategy}.csv" for strategy in ("", "_qna"))
    datasets = [Path(results) / f"{d}_{STEM}.csv" for d in ("healthy", "brain_metastases", "ms", "ms_flair")]
    summary = by_model(every, "Model-level Metrics")
    diagnosis = by_model(every, "Overall per-Model (diagnosis_name)")
    per_class = {(r["model"], r["class"]): r for r in section(every, "Per-Class Metrics (diagnosis_name)")}
    flair = by_model(datasets[-1], "Overall per-Model (diagnosis_name)")
    out = {}

    def rows(cells, n, groups=(MODELS_3D, MODELS_SLICES, MODELS_REFERENCE)):
        """One row per model of the paper; a model the script has not scored yet shows TBD."""
        return grouped(lambda key, shown: [shown] + (cells(key) if key in summary else [TBD] * n), groups)

    out["main"] = latex(
        "Diagnosis on IXI, MOLAB and T1-weighted MS together (\\%): balanced accuracy, macro-averaged precision, macro-F1 "
        "and weighted F1 over the three true classes, with 95\\% bootstrap intervals. A constant answer has a "
        "balanced accuracy of 33.3. Undetermined: scans without a usable diagnosis, counted as wrong. NV-Reason-CT: run "
        "pending. " + DAGGER_NOTE,
        "tab:main", "@{}lcrccr@{}",
        ["Model", "Bal.\\ acc.\\ [95\\% CI]", "Precision", "Macro-F1 [95\\% CI]", "Weighted F1 [95\\% CI]", "Undet."],
        rows(lambda k: [pc_ci(diagnosis[k]["accuracy_ci"]), pc(diagnosis[k]["precision_macro"]),
                        pc_ci(diagnosis[k]["f1_macro_ci"]), pc_ci(diagnosis[k]["f1_weighted_ci"]),
                        f"{float(summary[k]['uncertainty']):.1f}"], 5), "scriptsize", colsep="4pt")

    def class_cells(key):
        cells = [pc(per_class[key, c][m]) for c in CLASSES for m in ("precision", "recall", "f1")]
        return cells + [pc(flair[key]["accuracy"]) if key in flair else TBD]

    out["classes"] = latex(
        "Precision (P), recall (R) and F1 of each diagnosis on the three brain datasets (\\%). FLAIR: recall on the FLAIR "
        "scans of the same MS patients, a separate run; no other dataset is FLAIR. $^\\dagger$ Could not be validated.",
        "tab:classes", "@{}lrrrrrrrrrr@{}", ["Model"] + ["P", "R", "F1"] * 3 + ["R"], rows(class_cells, 10),
        "scriptsize", colsep="4pt").replace(
        "\\toprule", "\\toprule\n & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{\\textbf{{{c}}}}}" for c in CLASSES.values())
        + " & \\textbf{FLAIR} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\\cmidrule(l){11-11}")

    diagnosis_qna = by_model(qna, "Overall per-Model (diagnosis_name)")

    def strategy_cells(key):
        pair = [scores.get(key) for scores in (diagnosis, diagnosis_qna)]
        return [pc_ci(d[m]) if d else TBD for m in ("accuracy_ci", "f1_macro_ci") for d in pair]

    out["strategies"] = latex(
        "Prompting strategy: the six full-prompt models with the full prompt and asked field by field (Q\\&A), on the same "
        "scans (\\%, with 95\\% bootstrap intervals).", "tab:strategies", "@{}lcccc@{}",
        ["Model", "Bal.\\ acc., full", "Bal.\\ acc., Q\\&A", "Macro-F1, full", "Macro-F1, Q\\&A"],
        rows(strategy_cells, 4, (MODELS_SLICES_OWN,)), "scriptsize")

    modality, plane = (by_model(every, f"Overall per-Model ({f})") for f in ("modality", "plane"))
    sequences = [by_model(path, "Overall per-Model (specialized_sequence)") for path in datasets]

    def field_cells(key):
        return [pc(cells[key]["accuracy"]) if key in cells else TBD for cells in (modality, plane, *sequences)]

    out["fields"] = latex(
        "Descriptive fields (\\%): share of correct answers on the brain datasets. The true value is constant within a "
        "dataset (sequence: T1 for IXI and MS, T1C+ for MOLAB, FLAIR for MS FLAIR), so these are sanity checks. Modality "
        "and plane: IXI, MOLAB and T1-weighted MS together. The reference classifiers fill only the diagnosis and are not "
        "listed.",
        "tab:fields", "@{}lrrrrrr@{}",
        ["Model", "Modality", "Plane", "Seq.\\ IXI", "Seq.\\ MOLAB", "Seq.\\ MS", "Seq.\\ FLAIR"],
        rows(field_cells, 6, (MODELS_3D, MODELS_SLICES)))

    confident = with_confidence(Path(results) / f"{STEM}.jsonl")

    def reliability_cells(key):
        s, d = summary[key], diagnosis[key]
        latency = f"{float(s['median_latency_ms']) / 1000:.1f}" if s["median_latency_ms"] else "--"
        calibration = [f"{float(d[m]):.3f}" for m in ("ece", "brier", "auc")] if key in confident else ["--"] * 3
        return [f"{float(s['json_valid_pct']):.1f}", latency, *calibration]

    out["reliability"] = latex(
        "Reliability, efficiency and calibration on the brain datasets. Completed: scans whose run ended without an error "
        "(\\%); the others are left out of every score. Latency: median seconds per scan on the cluster, -- where it was not "
        "recorded. Expected calibration error (ECE, 10 bins), Brier score and AUC of the diagnosis confidence against the "
        "correctness of the diagnosis, only for models that give a confidence for every scan.",
        "tab:reliability", "@{}lrrrrr@{}", ["Model", "Completed", "Latency (s)", "ECE", "Brier", "AUC"],
        rows(reliability_cells, 5))
    return {name: text.replace("evaluation/stats.py", "evaluation/detailed_tex.py") for name, text in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default=str(MANU / "results"))
    ap.add_argument("--out", default=str(MANU / "paper" / "detailed"))
    a = ap.parse_args()
    results, out = Path(a.results), Path(a.out)
    for folder in ("tables", "figures"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    for name, text in tables(results).items():
        (out / "tables" / f"detailed_{name}.tex").write_text(text, encoding="utf-8")
    copied = 0
    for model in MODELS:
        name = re.sub(r"[/.:]", "_", model)  # as evaluate_detailed.py names its files
        for kind in ("class", "modality") if model in MODELS_3D else ("class",):  # rows sum to 1: diagonal = recall
            plot = results / "confusion_matrix" / f"cm_normrows_{kind}_{name}_all_{STEM}.pdf"
            if plot.exists():
                shutil.copyfile(plot, out / "figures" / f"cm_{kind}_{name}.pdf")
                copied += 1
    print(f"5 tables and {copied} confusion matrices written to {out}")


if __name__ == "__main__":
    main()
