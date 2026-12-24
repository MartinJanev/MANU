#!/usr/bin/env python3
"""Every number of the paper, from results/<model>/paper/ only: LaTeX tables and figures, none typed by hand.

A dataset of a run is scored only when it holds exactly the split's patients (one record each), otherwise its cells
are \\TBD. An error record or a null answer is a wrong answer, never a dropped one. The rules are fixed in
evaluation/PROTOCOL.md; change them there first.

Usage:  python3 -I evaluation/stats.py [--results results] [--out paper/tables] [--figures paper/figures]
                                       [--splits splits.json]      (the figures need matplotlib)
"""
import argparse
import collections
import itertools
import re
import sys
from pathlib import Path

import numpy as np

MANU = Path(__file__).resolve().parent.parent
if str(MANU) not in sys.path:  # the script runs with -I
    sys.path.insert(0, str(MANU))

from common.datasets import load_splits, patient_id  # noqa: E402
from evaluation.evaluate import (TRUTH_DIAG, _median_seconds, _read_jsonl, _run_files, class_metrics,  # noqa: E402
                                 field, norm)

BRAIN = ("ixi", "molab", "ms")
SEED, N_RESAMPLES = 0, 10000
# results/<name> -> the paper's name, in the order of the tables
# The colleague models (runs in results/colleague results/results/, found by model_dir) are paper models like the rest.
MODELS_3D = {"radfm-qna": "RadFM", "m3d-lamed-phi3": "M3D-LaMed-Phi-3", "m3d-lamed-llama2": "M3D-LaMed-Llama-2",
             "braingemma3d": "BrainGemma3D", "med-2e3": "Med-2E3", "photon-s1": "Photon-S1",
             "clinfusion-8b": "ClinFusion-8B", "radsight-4b": "RadSight-4B", "nv-reason-ct": "NV-Reason-CT"}
MODELS_SLICES_OWN = {"medgemma-1.5-4b": "MedGemma 1.5", "healthgpt-pro-27b": "HealthGPT-Pro", "lingshu-7b": "Lingshu",
                     "qoq-med-vl-7b": "QoQ-Med-VL", "fleming-vl-8b": "Fleming-VL", "qwen3-vl-8b": "Qwen3-VL"}
MODELS_SLICES = {**MODELS_SLICES_OWN, "hulu-med-7b": "Hulu-Med7B", "sgmri-qwen8b": "SGMRI-Qwen8B"}
MODELS_REFERENCE = {"hlip": "HLIP (reference)", "prima": "Prima (reference)"}
MODELS = {**MODELS_3D, **MODELS_SLICES, **MODELS_REFERENCE}
# No paper run yet: listed with \TBD cells (NV-Reason-CT failed its dev check; its colleague is rerunning it).
PENDING = {"nv-reason-ct"}
COLLEAGUE = "colleague results/results"
# Failed the validation gate of PROTOCOL.md on dev (decided 2026-11-23, before any run on the split paper): shown
# with a dagger, left out of the pairwise comparisons.
NOT_VALIDATED = {"radfm-qna"}
DAGGER_NOTE = ("$^\\dagger$ Ran, but could not be validated: on its authors' own example it gives the same answer to "
               "the image and to a blank input.")
# Why three colleague models score as they do (read from the metrics table, so no number is typed here)
COLLEAGUE_NOTE = (
    "SGMRI-Qwen8B answered short yes/no questions instead of the full-JSON prompt; contradictory answers leave "
    "the record empty and count as wrong, so its score follows its share of empty records (Table~\\ref{tab:metrics}, "
    "Unparseable: an empty record is not told apart from a failed parse). RadSight-4B: when its output was cut off inside the JSON, only the complete "
    "diagnosis before the break was kept; its other fields are empty. NV-Reason-CT: run pending.")
QNA_NATIVE = ("radfm-qna", "m3d-lamed-phi3", "m3d-lamed-llama2", "med-2e3")
TBD = "\\TBD"
# diagnosis -> its short name in the tables and figures (None: unparseable or no diagnosis)
ANSWER_NAMES = {"normal": "normal", "tumor": "tumor", "multiple sclerosis": "MS", "stroke": "stroke",
                "other abnormalities": "other", None: "no answer"}

Row = collections.namedtuple("Row", "patient pred meta error")


def model_dir(results, name):
    """results/<name>, or results/colleague results/results/<name> for a colleague's run."""
    for base in (Path(results), Path(results) / COLLEAGUE):
        if (base / name).is_dir():
            return base / name
    return Path(results) / name


def load_run(results, name, splits, split="paper"):
    """dataset -> rows sorted by patient, only for the datasets that are complete."""
    folder, run = model_dir(results, name) / split, {}
    if not folder.is_dir():
        return run
    for dataset, path in _run_files(folder).items():
        wanted = set(splits[split][dataset])
        rows = [Row(patient_id(dataset, r["input"]["image_path"]), r["output"].get("parsed_response"),
                    r["input"]["metadata"], r["output"].get("error")) for r in _read_jsonl(path)]
        patients = collections.Counter(r.patient for r in rows)
        if set(patients) - wanted or any(n > 1 for n in patients.values()):
            raise ValueError(f"{path}: records outside the split {split}, or two for one patient")
        if set(patients) == wanted:
            run[dataset] = sorted(rows, key=lambda r: r.patient)
    return run


def outcome(pred, error):
    if error or not pred or all(v is None for k, v in pred.items() if k != "scan_name"):
        return "unparseable"
    return "answered" if field(pred, "diagnosis_name") is not None else "abstained"


def complete(run):
    return set(BRAIN) <= set(run)


def correct(rows, dataset):
    return np.array([field(r.pred, "diagnosis_name") == TRUTH_DIAG[dataset] for r in rows])


def diagnosis(run):
    recall = {d: float(correct(run[d], d).mean()) for d in BRAIN}
    truth = [TRUTH_DIAG[d] for d in BRAIN for _ in run[d]]
    pred = [field(r.pred, "diagnosis_name") for d in BRAIN for r in run[d]]
    f1 = {}
    for c in set(truth):
        tp = sum(t == c == p for t, p in zip(truth, pred))
        total = truth.count(c) + pred.count(c)
        f1[c] = 2 * tp / total if total else 0.0
    m = class_metrics(truth, pred)
    return {"recall": recall, "bal_acc": m["bal_acc"], "accuracy": m["acc"], "macro_f1": m["macro_f1"],
            "weighted_f1": sum(f1[c] * truth.count(c) for c in f1) / len(truth)}


def interval(run):
    """95% bootstrap interval of the balanced accuracy, patients resampled within each dataset."""
    rng, total = np.random.default_rng(SEED), 0.0
    for d in BRAIN:
        ok = correct(run[d], d)
        # resampling n zeros and ones with replacement is a binomial draw
        total = total + rng.binomial(len(ok), ok.mean(), N_RESAMPLES) / len(ok) / len(BRAIN)
    low, high = np.percentile(total, (2.5, 97.5))
    return float(low), float(high)


def compare(a, b):
    """(balanced-accuracy difference a - b, two-sided p) on the same patients: paired sign-flip permutation."""
    rng, observed, flipped = np.random.default_rng(SEED), 0.0, np.zeros(N_RESAMPLES)
    for d in BRAIN:
        diff = correct(a[d], d).astype(int) - correct(b[d], d).astype(int)
        weight = 1 / (len(diff) * len(BRAIN))
        observed += diff.sum() * weight
        k = int(np.count_nonzero(diff))  # only the patients on which the two runs differ can flip
        if k:
            flipped += (2 * rng.binomial(k, 0.5, N_RESAMPLES) - k) * weight
    p = (np.count_nonzero(np.abs(flipped) >= abs(observed) - 1e-12) + 1) / (N_RESAMPLES + 1)
    return float(observed), float(p)


def holm(ps):
    adjusted, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(sorted(range(len(ps)), key=lambda i: ps[i])):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adjusted[i] = running
    return adjusted


def chest(run):
    tp = tn = positive = negative = 0
    for r in run["ct_rate"]:
        if r.meta.get("abnormalities") is None:
            continue
        answer = field(r.pred, "diagnosis_name")
        if r.meta["abnormalities"]:
            positive += 1
            tp += answer not in (None, "normal")
        else:
            negative += 1
            tn += answer == "normal"
    sensitivity = tp / positive if positive else 0.0
    specificity = tn / negative if negative else 0.0
    return {"sensitivity": sensitivity, "specificity": specificity, "bal_acc": (sensitivity + specificity) / 2,
            "n": positive + negative}


def fine(run, key):
    """primary_origin (MOLAB) or ms_type (MS): patients with a known truth, next to the majority answer."""
    rows = run["molab" if key == "primary_origin" else "ms"]
    pairs = [(field(r.meta, key), field(r.pred, key)) for r in rows if field(r.meta, key) is not None]
    if not pairs:
        return None
    truth, pred = [t for t, _ in pairs], [p for _, p in pairs]
    m = class_metrics(truth, pred)
    return {"n": len(pairs), "accuracy": m["acc"], "macro_f1": m["macro_f1"],
            "baseline": collections.Counter(truth).most_common(1)[0][1] / len(truth)}


def expected_sequence(dataset, flair=False):
    return "FLAIR" if flair else {"ixi": "T1", "molab": "T1C+", "ms": "T1"}[dataset]


def field_accuracy(rows, key, expected):
    return sum(field(r.pred, key) == norm(expected) for r in rows) / len(rows)


def position_agreement(results, name):
    """Share of scans whose diagnosis is the same in both option orders."""
    folder, agree = model_dir(results, name) / "paper", []
    for dataset, path in _run_files(folder, "_details.jsonl").items() if folder.is_dir() else ():
        if dataset not in BRAIN:
            continue
        for r in _read_jsonl(path):
            log = (r.get("details") or {}).get("diagnosis_name")
            if isinstance(log, dict) and not str(r["image_path"]).startswith("BLANK__"):
                agree.append(bool(log.get("agree")))
    return sum(agree) / len(agree) if agree else None


def blank_answers(results, name):
    folder, shown = model_dir(results, name) / "paper", []
    files = _run_files(folder, "_controls.jsonl") if folder.is_dir() else {}
    short = {"normal": "N", "tumor": "T", "multiple sclerosis": "MS", "stroke": "S", "other abnormalities": "O"}
    for d in BRAIN:
        rows = _read_jsonl(files[d]) if d in files else []
        if not rows:
            return None
        shown.append(short.get(field(rows[0]["output"].get("parsed_response"), "diagnosis_name"), "--"))
    return " / ".join(shown)


# ---------------------------------------------------------------- LaTeX
def num(x):
    return TBD if x is None else f"{100 * x:.1f}"


def signed(x):
    return TBD if x is None else f"${100 * x:+.1f}$"


def latex(caption, label, spec, header, rows, size="footnotesize", colsep=None):
    lines = ["% generated by evaluation/stats.py: do not edit", "\\begin{table}[htbp]", "\\centering",
             f"\\caption{{{caption}}}", f"\\label{{{label}}}", f"\\{size}",
             *([f"\\setlength{{\\tabcolsep}}{{{colsep}}}"] if colsep else []),
             f"\\begin{{tabular}}{{{spec}}}", "\\toprule",
             " & ".join(f"\\textbf{{{h}}}" if h else "" for h in header) + " \\\\", "\\midrule"]
    lines += ["\\midrule" if row is None else " & ".join(str(c) for c in row) + " \\\\" for row in rows]
    return "\n".join(lines + ["\\bottomrule", "\\end{tabular}", "\\end{table}"]) + "\n"


def shown_name(key, shown):
    return shown + "$^\\dagger$" if key in NOT_VALIDATED else shown


def grouped(make_row, groups=(MODELS_3D, MODELS_SLICES, MODELS_REFERENCE)):
    rows = []
    for group in groups:
        if rows:
            rows.append(None)
        rows += [make_row(key, shown_name(key, shown)) for key, shown in group.items()]
    return rows


def acquisition_baseline(results):
    path = Path(results) / "site_baseline_paper.md"
    found = re.search(r"\| all \| ([\d.]+)%", path.read_text(encoding="utf-8")) if path.exists() else None
    return float(found.group(1)) / 100 if found else None


def write_tables(results, out, splits):
    results, out = Path(results), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cache = {}

    def run(name):
        if name not in cache:
            cache[name] = load_run(results, name, splits)
        return cache[name]

    def save(name, text):
        (out / f"results_{name}.tex").write_text(text, encoding="utf-8")

    n = {d: len(splits["paper"][d]) for d in splits["paper"]}
    run_dirs = PENDING | {name for name in MODELS if (model_dir(results, name) / "paper").is_dir()}

    def grouped(make_row, groups=(MODELS_3D, MODELS_SLICES, MODELS_REFERENCE)):
        """The module's grouped(), without the models never run (no results/<model>/paper): only a run in
        progress shows TBD."""
        return globals()["grouped"](make_row, tuple({k: v for k, v in g.items() if k in run_dirs} for g in groups))

    def main_row(key, shown):
        r, flair = run(key), run(f"{key}-flair")
        recalls = [num(float(correct(r[d], d).mean()) if d in r else None) for d in BRAIN]
        bal = top = TBD
        if complete(r):
            low, high = interval(r)
            bal = f"{num(diagnosis(r)['bal_acc'])} [{num(low)}, {num(high)}]"
            brain = [x for d in BRAIN for x in r[d]]
            answer, count = collections.Counter(field(x.pred, "diagnosis_name") for x in brain).most_common(1)[0]
            top = f"{ANSWER_NAMES[answer]} {num(count / len(brain))}"
        return [shown, *recalls, bal, num(float(correct(flair["ms"], "ms").mean()) if "ms" in flair else None),
                num(chest(r)["bal_acc"]) if "ct_rate" in r else TBD, top]

    rows = grouped(main_row)
    rows += [None, ["Constant answer", "--", "--", "--", num(1 / 3), "--", num(0.5), "--"],
             ["Acquisition only", "--", "--", "--", num(acquisition_baseline(results)), "--", "--", "--"]]
    save("main", latex(
        f"Main results (\\%). Recall of the diagnosis per dataset (IXI $n={n['ixi']}$, MOLAB $n={n['molab']}$, MS "
        f"T1 $n={n['ms']}$) and their balanced accuracy with its 95\\% bootstrap interval, the primary outcome. FLAIR: "
        "recall on MS FLAIR only, as no other dataset is FLAIR. Chest CT: balanced accuracy of normal versus abnormal "
        f"(CT-RATE, $n={n['ct_rate']}$). Top answer: the diagnosis a model gives most often on the brain "
        "datasets, with its share. An unparseable answer counts as wrong. Acquisition only: a classifier that sees "
        "voxel spacing, volume shape and intensity percentiles, but no anatomy. " + DAGGER_NOTE + " " + COLLEAGUE_NOTE,
        "tab:main", "@{}lrrrcrrl@{}",
        ["Model", "IXI", "MOLAB", "MS", "Bal.\\ acc.\\ [95\\% CI]", "FLAIR", "Chest CT", "Top answer"],
        rows, "scriptsize"))

    def other_row(key, shown):
        r, flair = run(key), run(f"{key}-flair")
        c = chest(r) if "ct_rate" in r else None
        cells = [num(c and c["sensitivity"]), num(c and c["specificity"])]
        if key in MODELS_REFERENCE:  # HLIP and Prima fill only the diagnosis
            return [shown, *cells] + ["--"] * 6
        brain = [x for d in BRAIN for x in r[d]] if complete(r) else None
        cells += [num(brain and field_accuracy(brain, "modality", "MRI")),
                  num(brain and field_accuracy(brain, "plane", "axial"))]
        cells += [num(field_accuracy(r[d], "specialized_sequence", expected_sequence(d)) if d in r else None)
                  for d in BRAIN]
        cells.append(num(field_accuracy(flair["ms"], "specialized_sequence", "FLAIR") if "ms" in flair else None))
        return [shown, *cells]

    save("other", latex(
        "Chest CT and descriptive fields (\\%). Chest CT (CT-RATE): sensitivity and specificity of normal versus "
        "abnormal. Descriptive fields, correct share on the brain datasets: sanity checks, as their true value is "
        "constant within a dataset (sequence: T1 for IXI and MS, T1C+ for MOLAB, FLAIR for MS FLAIR). The reference "
        "classifiers fill only the diagnosis; BrainGemma3D's prompt names FLAIR.",
        "tab:other", "@{}lrrrrrrrr@{}",
        ["Model", "Sens.", "Spec.", "Modality", "Plane", "Seq.\\ IXI", "Seq.\\ MOLAB", "Seq.\\ MS", "Seq.\\ FLAIR"],
        grouped(other_row), "scriptsize", colsep="4pt"))

    baselines = {}

    def fine_row(key, shown):
        r, cells = run(key), [shown]
        for name, dataset in (("primary_origin", "molab"), ("ms_type", "ms")):
            f = fine(r, name) if dataset in r else None
            if f:
                baselines[name] = f["baseline"]
            cells += [num(f and f["accuracy"]), num(f and f["macro_f1"])]
        return cells

    rows = grouped(fine_row, (MODELS_3D, MODELS_SLICES))
    rows += [None, ["Majority class", num(baselines.get("primary_origin")), "--", num(baselines.get("ms_type")), "--"]]
    save("fine", latex("Fine-grained fields (\\%): primary origin (MOLAB) and MS subtype (patients with a subtype "
                       "in the schema).", "tab:fine", "@{}lrrrr@{}",
                       ["Model", "Origin acc.", "Origin M-F1", "Subtype acc.", "Subtype M-F1"], rows))

    tests, ps = {}, []
    for key in MODELS_SLICES_OWN:
        full, qna = run(key), run(f"{key}-qna")
        if complete(full) and complete(qna):
            diff, p = compare(qna, full)
            tests[key] = (diagnosis(full)["bal_acc"], diagnosis(qna)["bal_acc"], diff, len(ps))
            ps.append(p)
    adjusted = holm(ps)

    def strategies_row(key, shown):
        cells = [shown]
        if key in tests:
            full, qna, diff, i = tests[key]
            cells += [num(full), num(qna), f"{signed(diff)} ({adjusted[i]:.3f})",
                      num(position_agreement(results, f"{key}-qna"))]
        else:
            cells += [TBD] * 4
        for name, dataset in (("primary_origin", "molab"), ("ms_type", "ms")):
            base, prior = (fine(r, name) if dataset in r else None for r in (run(key), run(f"{key}-prior")))
            cells.append(f"{num(base and base['accuracy'])} $\\rightarrow$ {num(prior and prior['accuracy'])}")
        return cells

    rows = grouped(strategies_row, (MODELS_SLICES_OWN,))
    rows += [None, ["Majority class", "--", "--", "--", "--", num(baselines.get("primary_origin")),
                    num(baselines.get("ms_type"))]]
    save("strategies", latex(
        "Prompting and prior knowledge, for the six full-prompt models on the same patients (\\%). Left: balanced "
        "accuracy of the diagnosis with the full prompt and asked field by field (Q\\&A), their difference with its "
        "Holm-corrected paired permutation $p$, and the share of Q\\&A answers that survive reversing the options. "
        "Right: accuracy of the primary origin (MOLAB) and the MS subtype, base $\\rightarrow$ prior (without "
        "$\\rightarrow$ with the diagnosis stated in the prompt).",
        "tab:strategies", "@{}lrrrrcc@{}",
        ["Model", "Full prompt", "Q\\&A", "Difference ($p$)", "Order-stable", "Origin", "Subtype"], rows, "scriptsize"))

    def metrics_row(key, shown):
        r = run(key)
        if not complete(r):
            return [shown] + [TBD] * 8
        d, rows_brain = diagnosis(r), [x for dataset in BRAIN for x in r[dataset]]
        kinds = collections.Counter(outcome(x.pred, x.error) for x in rows_brain)
        stable = num(position_agreement(results, key)) if key in QNA_NATIVE else "--"
        blank = blank_answers(results, key)
        seconds = _median_seconds(model_dir(results, key) / "paper", BRAIN)
        return [shown, num(d["accuracy"]), num(d["macro_f1"]), num(d["weighted_f1"]),
                num(kinds["unparseable"] / len(rows_brain)), num(kinds["abstained"] / len(rows_brain)), stable,
                blank or TBD, "--" if seconds is None else f"{seconds:.1f}"]

    save("metrics", latex(
        "Further diagnosis metrics and failure modes on the brain datasets (\\%): accuracy, macro-F1 and weighted F1 "
        "of the diagnosis; unparseable output and parsed answers without a diagnosis; the share of Q\\&A answers that "
        "survive reversing the options; and the diagnosis given to a blank volume (IXI / MOLAB / MS; N normal, "
        "T tumor, MS multiple sclerosis, S stroke, O other, -- none). Time: median seconds per scan on shared cluster "
        "nodes, so approximate; -- not recorded. " + DAGGER_NOTE + " " + COLLEAGUE_NOTE,
        "tab:metrics", "@{}lrrrrrrcr@{}",
        ["Model", "Acc.", "M-F1", "W-F1", "Unparseable", "Abstained", "Order-stable", "Blank", "Time (s)"],
        grouped(metrics_row), "scriptsize", colsep="3.5pt"))


def pairwise(run):
    """(names, {(a, b): (b minus a, Holm-corrected p)}): one family of paired tests over every pair of validated
    models with a complete run, Prima included (PROTOCOL.md, Deviations, 2026-12-08)."""
    names = [m for m in MODELS if m not in NOT_VALIDATED and complete(run(m))]  # a model not run yet is not listed
    pairs = list(itertools.combinations(names, 2))
    compared = [compare(run(b), run(a)) for a, b in pairs]
    return names, {pair: (diff, p) for pair, (diff, _), p in zip(pairs, compared, holm([p for _, p in compared]))}


# Figure colours: the dataviz skill's reference palette, slots 1-5 in its fixed order, checked with its validator on
# white (adjacent pairs: CVD dE >= 11.8, normal vision >= 20.5); "no answer" is a neutral grey on purpose.
ANSWER_COLORS = {"normal": "#257de0", "tumor": "#f47230", "multiple sclerosis": "#00b894", "stroke": "#f2a600",
                 "other abnormalities": "#ee7fac", None: "#5e5e5e"}
INK, MUTED = "#191919", "#666666"
GROUP_NAMES = ("Natively 3D MLLMs", "Slice and video MLLMs", "Reference classifiers")
# One colour per model family, shared with the pipeline figure: reference palette violet (slot 7) and green (slot 6),
# all-pairs CVD dE 29.9, normal vision 37.4 on white; the reference classifiers stay in ink, as the baseline.
GROUP_COLORS = ("#6a4ce2", "#008a17", INK)
# Diverging pair of the reference palette (blue <-> red, grey midpoint) for signed differences
DIVERGING = ("#1757ac", "#efefef", "#ec4647")
# Sequential blue ramp of the reference palette (white for 0), for shares
SEQUENTIAL = ("#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e")


def figure_rows(results, splits):
    """(group name, [(key, label, run)]) for the complete runs, each group sorted by balanced accuracy."""
    groups = []
    for title, family, group in zip(GROUP_NAMES, ("3d", "slices", "reference"),
                                    (MODELS_3D, MODELS_SLICES, MODELS_REFERENCE)):
        runs = [(key, shown + ("\u2020" if key in NOT_VALIDATED else ""),
                 load_run(results, key, splits))
                for key, shown in group.items()]
        runs = sorted((x for x in runs if complete(x[2])), key=lambda x: -diagnosis(x[2])["bal_acc"])
        if runs:
            groups.append((title, runs))
    return groups


def write_figures(results, out, splits):
    """Figure 1, balanced_accuracy.pdf: every model with its 95% interval against the two baselines.
    Figure 3, answers.pdf: what each model answers on each brain dataset, as a heatmap of shares.
    pairs.pdf: the pairwise tests of the protocol as a heatmap (appendix)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    groups = figure_rows(results, splits)
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": INK, "pdf.fonttype": 42})
    labels, y, ticks, headers, pos = [], [], [], [], 0.0
    colors = dict(zip(GROUP_NAMES, GROUP_COLORS))
    for title, runs in groups:  # top to bottom: a group header, then its models
        headers.append((title, pos))
        pos += 1
        for key, label, run in runs:
            labels.append((label, run, colors[title]))
            ticks.append(pos)
            pos += 1
        pos += 0.4
    height = 0.6 + 0.17 * pos

    # Figure 1: balanced accuracy, coloured by model family (the groups are also labelled)
    fig, ax = plt.subplots(figsize=(6.2, height))
    ax.axvspan(0, 100 / 3, color="#f4f4f4", zorder=0, lw=0)  # worse than a constant answer
    for (label, run, color), t in zip(labels, ticks):
        d, (low, high) = diagnosis(run), interval(run)
        ax.plot([100 * low, 100 * high], [t, t], color=color, lw=2, solid_capstyle="round")
        ax.plot(100 * d["bal_acc"], t, "o", color=color, ms=6.5, mec="white", mew=1.2)
    for x, text, style in ((100 / 3, "constant answer", "--"),
                           (100 * (acquisition_baseline(results) or float("nan")), "acquisition only", ":")):
        ax.axvline(x, color=MUTED, lw=1, ls=style, zorder=0)
        ax.text(x + 1, -0.9, text, color=MUTED, va="center")
    for title, t in headers:  # on a white patch, so a baseline line passes behind it
        ax.text(0, t, title, fontweight="bold", va="center", bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.set_yticks(ticks, [label for label, _, _ in labels])
    ax.set_ylim(pos - 0.2, -1.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Balanced accuracy of the diagnosis on IXI, MOLAB and MS (%), with 95% interval")
    ax.grid(axis="x", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "balanced_accuracy.pdf", metadata={"CreationDate": None})
    plt.close(fig)

    # Figure 3: answer shares as a heatmap. Rows: models (grouped as in Figure 2); columns: every possible answer,
    # within each true dataset. One sequential hue (the palette's blue ramp); the correct answer is outlined.
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    ramp = LinearSegmentedColormap.from_list("blue", SEQUENTIAL)
    answers = list(ANSWER_COLORS)  # normal, tumor, MS, stroke, other, no answer
    gap = 0.6  # between the dataset blocks
    block = len(answers) + gap
    fig, ax = plt.subplots(figsize=(6.2, 1.15 + 0.2 * pos))
    for (label, run, _), t in zip(labels, ticks):
        for b, dataset in enumerate(BRAIN):
            counts = collections.Counter(field(r.pred, "diagnosis_name") for r in run[dataset])
            for a, answer in enumerate(answers):
                share = 100 * counts[answer] / len(run[dataset])
                x = b * block + a
                ax.add_patch(Rectangle((x, t - 0.5), 1, 1, facecolor=ramp(share / 100), edgecolor="white", lw=1))
                text = "0" if share == 0 else "<1" if share < 0.5 else f"{share:.0f}"  # every cell shows its value
                ax.text(x + 0.5, t, text, ha="center", va="center", fontsize=6,
                        color="white" if share >= 55 else MUTED if share == 0 else INK)
            right = answers.index(TRUTH_DIAG[dataset])  # the correct answer, outlined
            ax.add_patch(Rectangle((b * block + right, t - 0.5), 1, 1, fill=False, edgecolor=INK, lw=1.3))
    for title, t in headers:
        ax.text(0, t, title, fontweight="bold", va="center")
    for b, dataset in enumerate(BRAIN):
        name = {"ixi": "IXI", "molab": "MOLAB", "ms": "MS (T1)"}[dataset]
        ax.annotate(f"{name}: truth {ANSWER_NAMES[TRUTH_DIAG[dataset]]}", (b * block + len(answers) / 2, 1),
                    xycoords=("data", "axes fraction"), xytext=(0, 36), textcoords="offset points",
                    ha="center", va="bottom", fontweight="bold")  # above the rotated answer names
    ax.set_xticks([b * block + a + 0.5 for b in range(len(BRAIN)) for a in range(len(answers))],
                  [ANSWER_NAMES[a] for _ in BRAIN for a in answers], rotation=90, fontsize=6.5)
    ax.xaxis.tick_top()
    ax.set_yticks(ticks, [label for label, _, _ in labels])
    ax.set_xlim(-0.1, len(BRAIN) * block - gap + 0.1)
    ax.set_ylim(pos - 0.4, -0.6)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "answers.pdf", metadata={"CreationDate": None})
    plt.close(fig)

    # Figure 3 (appendix), pairs.pdf: every pre-registered pairwise test, row minus column
    from matplotlib.colors import LinearSegmentedColormap

    cache = {}

    def run_of(name):
        if name not in cache:
            cache[name] = load_run(results, name, splits)
        return cache[name]

    names, by_pair = pairwise(run_of)
    n = len(names)
    grid = np.full((n, n), np.nan)
    stars = np.zeros((n, n), dtype=bool)
    for (a, b), (diff, p) in by_pair.items():
        i, j = names.index(b), names.index(a)  # row b, column a: b minus a
        grid[i, j], stars[i, j] = 100 * diff, p < 0.05
    limit = np.nanmax(np.abs(grid)) if by_pair else 1.0
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    image = ax.imshow(grid, cmap=LinearSegmentedColormap.from_list("div", DIVERGING), vmin=-limit, vmax=limit)
    for i in range(n):
        for j in range(n):
            if not np.isnan(grid[i, j]):
                strong = abs(grid[i, j]) > 0.75 * limit  # white text only on the darkest cells
                value = round(grid[i, j])
                ax.text(j, i, (f"{value:+d}" if value else "0") + ("*" if stars[i, j] else ""), ha="center", va="center",
                        fontsize=6.5, color="white" if strong else INK)
    short = [MODELS[m].replace(" (reference)", "") for m in names]
    ax.set_xticks(range(n), short, rotation=45, ha="right")
    ax.set_yticks(range(n), short)
    ax.set_xlim(-0.5, n - 1.5)
    ax.set_ylim(n - 0.5, 0.5)  # the lower triangle only
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    bar = fig.colorbar(image, ax=ax, shrink=0.75, pad=0.02)
    bar.set_label("Row minus column, balanced-accuracy points")
    bar.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "pairs.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default=str(MANU / "results"))
    ap.add_argument("--out", default=str(MANU / "paper" / "tables"))
    ap.add_argument("--figures", default=str(MANU / "paper" / "figures"))
    ap.add_argument("--splits", default=str(MANU / "splits.json"))
    a = ap.parse_args()
    splits = load_splits(a.splits)
    write_tables(a.results, a.out, splits)
    print(f"tables written to {a.out}")
    write_figures(a.results, a.figures, splits)
    print(f"figures written to {a.figures}")


if __name__ == "__main__":
    main()
