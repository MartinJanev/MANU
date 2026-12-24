#!/usr/bin/env python3
"""The output of evaluation/evaluate_detailed.py as LaTeX, for the second version of the paper (paper/detailed/).

Computes no score: the tables are cells of results/all_paper_eval_{all,healthy,ms}.csv, the figures are copies of the
confusion matrices in results/confusion_matrix/. Run evaluate_detailed.py first when results/all_paper.jsonl changed
(its bootstrap has no seed, so the intervals move a little at every run).

Not taken from the CSVs, because they would mislead:
  the sequence on MOLAB and MS FLAIR: the records' modality_subtype is "T1" there, the scans are T1C+ and FLAIR
  the calibration of a model without a confidence for every scan: a missing confidence is scored as 0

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

STEM = "all_paper"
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
    """Models whose every scored brain record has a diagnosis confidence."""
    missing, seen = set(), set()
    for r in _read_jsonl(jsonl):
        if r["output"].get("status") != "success" or r["input"]["metadata"].get("class") is None:
            continue
        model = r["input"]["model_requested"]
        seen.add(model)
        if (r["output"].get("parsed_response") or {}).get("diagnosis_confidence") is None:
            missing.add(model)
    return seen - missing


def tables(results):
    """name -> LaTeX"""
    every, healthy, ms = (Path(results) / f"{STEM}_eval_{d}.csv" for d in ("all", "healthy", "ms"))
    summary = by_model(every, "Model-level Metrics")
    diagnosis = by_model(every, "Overall per-Model (diagnosis_name)")
    per_class = {(r["model"], r["class"]): r for r in section(every, "Per-Class Metrics (diagnosis_name)")}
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
        flair = per_class.get((f"{key}-flair", "multiple sclerosis"))
        return cells + [pc(flair["recall"]) if flair else TBD]

    out["classes"] = latex(
        "Precision (P), recall (R) and F1 of each diagnosis on the three brain datasets (\\%). FLAIR: recall on the FLAIR "
        "scans of the same MS patients, a separate run; no other dataset is FLAIR. $^\\dagger$ Could not be validated.",
        "tab:classes", "@{}lrrrrrrrrrr@{}", ["Model"] + ["P", "R", "F1"] * 3 + ["R"], rows(class_cells, 10),
        "scriptsize", colsep="4pt").replace(
        "\\toprule", "\\toprule\n & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{\\textbf{{{c}}}}}" for c in CLASSES.values())
        + " & \\textbf{FLAIR} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\\cmidrule(l){11-11}")

    def strategy_cells(key):
        pair = [diagnosis.get(k) for k in (key, f"{key}-qna")]
        return [pc_ci(d[m]) if d else TBD for m in ("accuracy_ci", "f1_macro_ci") for d in pair]

    out["strategies"] = latex(
        "Prompting strategy: the six full-prompt models with the full prompt and asked field by field (Q\\&A), on the same "
        "scans (\\%, with 95\\% bootstrap intervals).", "tab:strategies", "@{}lcccc@{}",
        ["Model", "Bal.\\ acc., full", "Bal.\\ acc., Q\\&A", "Macro-F1, full", "Macro-F1, Q\\&A"],
        rows(strategy_cells, 4, (MODELS_SLICES_OWN,)), "scriptsize")

    modality, plane = (by_model(every, f"Overall per-Model ({f})") for f in ("modality", "plane"))
    seq_ixi, seq_ms = (by_model(p, "Overall per-Model (specialized_sequence)") for p in (healthy, ms))
    axial = {r["model"]: int(r["support"]) for r in section(every, "Per-Plane Metrics (axial_plane vs plane)")
             if r["lines"] == "axial"}
    n_all = max(axial.values())

    def field_cells(key):
        mark = "$^*$" if axial[key] < n_all else ""
        return [pc(modality[key]["accuracy"]), pc(plane[key]["accuracy"]) + mark, pc(seq_ixi[key]["accuracy"]),
                pc(seq_ms[key]["accuracy"])]

    out["fields"] = latex(
        "Descriptive fields (\\%): share of correct answers on the brain datasets. The true value is constant within a "
        "dataset, so these are sanity checks. Sequence is shown where the records hold the true one: T1 for IXI and for "
        f"T1-weighted MS. $^*$ Scored on MOLAB and MS only ({min(axial[k] for k in MODELS if k in axial)} scans): these runs' IXI records "
        "carry no plane. The reference classifiers fill only the diagnosis and are not listed.",
        "tab:fields", "@{}lrrrr@{}", ["Model", "Modality", "Plane", "Sequence, IXI", "Sequence, MS"],
        rows(field_cells, 4, (MODELS_3D, MODELS_SLICES)))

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
            plot = results / "confusion_matrix" / f"cm_normrows_{kind}_{name}_{STEM}_eval_all.pdf"
            if plot.exists():
                shutil.copyfile(plot, out / "figures" / f"cm_{kind}_{name}.pdf")
                copied += 1
    print(f"5 tables and {copied} confusion matrices written to {out}")


if __name__ == "__main__":
    main()
