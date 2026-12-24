#!/usr/bin/env python3
"""The plots of the professor's evaluation/create_plots.py (kept as he sent it) for this study's results.

Same input (the CSVs of evaluation/evaluate_detailed.py, read with his load_sectioned_csv) and the same plots. His script
is not run directly, because on our results its plots would mislead or not apply. What differs here:
  rows          only the paper's models, in the order and under the names of its tables (the CSVs also hold the -flair,
                -qna and -prior runs, which are not other models); marker shape = model family, 18 colours are too many
  accuracy      is the balanced accuracy, and is called so
  macro-F1      over the three true classes, as in the paper (the model-level column also averages over wrong answers)
  ECE           only for models with a confidence for every scan (a missing one is scored as 0)
  cost          0 for every local run: the median time per scan instead
  tasks         share of correct answers; no "diagnosis detailed" (not scored); the sequence on IXI and MS T1 only (the
                records call MOLAB and FLAIR "T1" too)
  zero/few shot full prompt / Q&A
  datasets      one recall per dataset; no heatmap per class within a dataset, each of ours has a single class
  colours       one scale, 0-100, in every heatmap (his are scaled within the figure or the column)

Usage:  python3 -I evaluation/paper_plots.py [--results results] [--out results/plots]
        (needs numpy, pandas, matplotlib, seaborn; writes a PNG and a PDF of each plot)
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")  # save figures to files only, never open a window
import matplotlib.pyplot as plt  # noqa: E402

MANU = Path(__file__).resolve().parent.parent
if str(MANU) not in sys.path:  # the script runs with -I
    sys.path.insert(0, str(MANU))

from evaluation.create_plots import load_sectioned_csv  # noqa: E402
from evaluation.detailed_tex import STEM, with_confidence  # noqa: E402
from evaluation.stats import (  # noqa: E402
    GROUP_NAMES, MODELS, MODELS_3D, MODELS_REFERENCE, MODELS_SLICES, MODELS_SLICES_OWN, NOT_VALIDATED)

FAMILIES = dict(zip(GROUP_NAMES, (MODELS_3D, MODELS_SLICES, MODELS_REFERENCE)))
MARKERS = dict(zip(GROUP_NAMES, ("o", "s", "D")))
CONSTANT = 100 / 3  # balanced accuracy of a constant answer


# ---------- the numbers of each plot, as tables (index: run, in %) ----------

def load(results, dataset="all"):
    return load_sectioned_csv(Path(results) / f"{STEM}_eval_{dataset}.csv")


def accuracy(sections, field):
    """run -> share of correct answers of a field; for the diagnosis, the mean over the true classes."""
    return 100 * sections[f"Overall per-Model ({field})"].set_index("model")["accuracy"]


def summary_table(results):
    every = load(results)
    diagnosis = every["Overall per-Model (diagnosis_name)"].set_index("model")
    metrics = every["Model-level Metrics"].set_index("model")
    table = pd.DataFrame({
        "Balanced accuracy": 100 * diagnosis["accuracy"], "Macro-F1": 100 * diagnosis["f1_macro"],
        "Weighted F1": 100 * diagnosis["f1_weighted"], "ece": diagnosis["ece"],
        "seconds": metrics["median_latency_ms"] / 1000})
    table.loc[~table.index.isin(with_confidence(Path(results) / f"{STEM}.jsonl")), "ece"] = np.nan
    return table.loc[[m for m in MODELS if m in table.index]]


def class_table(results):
    per_class = load(results)["Per-Class Metrics (diagnosis_name)"].pivot(index="model", columns="class", values="f1")
    names = {"controls": "Healthy", "tumor": "Metastases", "multiple sclerosis": "MS (T1)"}
    return 100 * per_class.loc[[m for m in MODELS if m in per_class.index], list(names)].rename(columns=names)


def dataset_table(results):
    recall = {name: accuracy(load(results, dataset), "diagnosis_name") for name, dataset in
              (("IXI", "healthy"), ("MOLAB", "brain_metastases"), ("MS (T1)", "ms"))}
    recall["MS (FLAIR)"] = recall["MS (T1)"].filter(like="-flair").rename(lambda m: m.removesuffix("-flair"))
    table = pd.DataFrame(recall)
    return table.loc[[m for m in MODELS if m in table.index]]


def task_table(results, runs=tuple(MODELS)):
    every, healthy, ms = (load(results, d) for d in ("all", "healthy", "ms"))
    table = pd.DataFrame({
        "Diagnosis": accuracy(every, "diagnosis_name"), "Modality": accuracy(every, "modality"),
        "Plane": accuracy(every, "plane"), "Sequence (IXI)": accuracy(healthy, "specialized_sequence"),
        "Sequence (MS T1)": accuracy(ms, "specialized_sequence")})
    table.loc[table.index.isin(MODELS_REFERENCE), table.columns != "Diagnosis"] = np.nan  # they fill only the diagnosis
    return table.loc[[m for m in runs if m in table.index]]


# ---------- the plots ----------

def shown(model):
    return MODELS[model] + ("$^\\dagger$" if model in NOT_VALIDATED else "")


def save(fig, out, name):
    for kind, options in (("png", {"dpi": 300}), ("pdf", {"metadata": {"CreationDate": None}})):
        fig.savefig(Path(out) / f"{name}.{kind}", bbox_inches="tight", **options)
    plt.close(fig)


def scatter(table, x, y, xlabel, ylabel, out, name):
    """His figures 1-3: one point per model, names on the right."""
    models = [m for m in MODELS if m in table.index]
    color_map = dict(zip(models, plt.colormaps["tab20"](np.linspace(0, 1, len(models)))))  # the same in every plot
    data = table.dropna(subset=[x, y]).rename_axis("model").reset_index()
    data["family"] = [next(f for f, members in FAMILIES.items() if m in members) for m in data["model"]]

    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    sns.scatterplot(data=data, x=x, y=y, hue="model", style="family", markers=MARKERS, s=70, edgecolor="w",
                    palette=color_map, legend=False, zorder=3, ax=ax)
    line = ax.axhline if y == "Balanced accuracy" else ax.axvline
    line(CONSTANT, color="0.4", lw=1, ls="--", zorder=2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, color="0.9", lw=0.6)
    ax.set_axisbelow(True)

    # legend (model names on the right), by family
    handles = []
    for family, members in data.groupby("family", sort=False)["model"]:
        handles.append(plt.Line2D([], [], ls="", label=family))
        handles += [plt.Line2D([], [], marker=MARKERS[family], color="w", markerfacecolor=color_map[m], markersize=7,
                               label=shown(m)) for m in members]
    handles.append(plt.Line2D([], [], color="0.4", lw=1, ls="--", label="constant answer"))
    legend = ax.legend(handles=handles, bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0, frameon=False)
    for text in legend.get_texts():
        if text.get_text() in FAMILIES:
            text.set_fontweight("bold")
    return save(fig, out, name)


def heatmap(table, labels, label, out, name, rules=(), marks=None):
    """His heatmap of models x columns. rules: a line above these rows; marks: text after a value."""
    vals = table.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(0.55 + 0.46 * vals.shape[1], 0.9 + 0.2 * vals.shape[0]))
    im = ax.imshow(np.nan_to_num(vals), aspect="auto", interpolation="nearest", cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(np.arange(vals.shape[1]), table.columns, rotation=30, ha="right")
    ax.set_yticks(np.arange(vals.shape[0]), labels)
    ax.tick_params(length=0)

    # Subtle cell grid
    ax.set_xticks(np.arange(-0.5, vals.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, vals.shape[0], 1), minor=True)
    ax.grid(which="minor", color="0.85", linestyle="-", linewidth=0.6)
    ax.tick_params(which="minor", bottom=False, left=False)
    for row in rules:
        ax.axhline(row - 0.5, color="black", lw=0.9)

    # Annotate values with automatically chosen text color
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            text = "\u2013" if np.isnan(v) else f"{v:.1f}" + (marks or {}).get((table.index[i], table.columns[j]), "")
            ax.text(j, i, text, ha="center", va="center", color="white" if v > 60 else "black", fontsize=7)

    bar = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, aspect=35, label=label)
    bar.outline.set_visible(False)
    return save(fig, out, name)


def family_rules(models):
    """The rows where the next model family starts."""
    family = [next(i for i, members in enumerate(FAMILIES.values()) if m in members) for m in models]
    return [i for i in range(1, len(family)) if family[i] != family[i - 1]]


def plot_all(results, out):
    table = summary_table(results)
    scatter(table, "Macro-F1", "Balanced accuracy", "Macro-F1 (%)", "Balanced accuracy (%)", out,
            "fig1_accuracy_vs_macroF1")
    scatter(table, "Balanced accuracy", "ece", "Balanced accuracy (%)", "ECE (lower is better)", out,
            "fig2_ece_vs_accuracy")
    scatter(table, "seconds", "Balanced accuracy", "Median time per scan (s)", "Balanced accuracy (%)", out,
            "fig3_latency_vs_accuracy")

    # bars, without the ECE, for which lower is better and which most models do not have
    bars = table[["Balanced accuracy", "Macro-F1", "Weighted F1"]].rename(index=shown).rename_axis("model").reset_index()
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    sns.barplot(data=bars.melt(id_vars="model", var_name="metric"), x="model", y="value", hue="metric", ax=ax)
    ax.tick_params(axis="x", rotation=90)
    ax.legend(bbox_to_anchor=(1, 1), loc="upper left", frameon=False)
    ax.set_xlabel("")
    ax.set_ylabel("Metric value (%)")
    save(fig, out, "fig4_metrics")

    # heatmap f1 models per class
    classes = class_table(results)
    heatmap(classes, classes.index.map(shown), "F1 (%)", out, "per_class_f1_heatmap", family_rules(classes.index))


def plot_heatmaps_full_qna(results, out):  # his plot_heatmaps_zero_few_shot
    planes = load(results)["Per-Plane Metrics (axial_plane vs plane)"].query("lines == 'axial'").set_index("model")["support"]
    marks = {(m, "Plane"): "*" for m in planes.index[planes < planes.max()]}  # IXI records without a plane
    tasks = task_table(results)
    heatmap(tasks, tasks.index.map(shown), "Correct answers (%)", out, "heatmap_tasks", family_rules(tasks.index), marks)

    pairs = task_table(results, [m + suffix for m in MODELS_SLICES_OWN for suffix in ("", "-qna")])
    labels = [f"{MODELS[m.removesuffix('-qna')]}, {'Q&A' if m.endswith('-qna') else 'full prompt'}" for m in pairs.index]
    heatmap(pairs, labels, "Correct answers (%)", out, "heatmap_tasks_full_qna", range(2, len(pairs), 2))


def plot_datasets(results, out):
    recall = dataset_table(results)
    heatmap(recall, recall.index.map(shown), "Recall (%)", out, "per_dataset_recall_heatmap", family_rules(recall.index))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default=str(MANU / "results"))
    ap.add_argument("--out", default=str(MANU / "results" / "plots"))
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "legend.fontsize": 7, "pdf.fonttype": 42})  # printed at full size
    for plot in (plot_all, plot_heatmaps_full_qna, plot_datasets):
        plot(a.results, a.out)
    print(f"{len(list(Path(a.out).glob('*.pdf')))} plots in {a.out}")


if __name__ == "__main__":
    main()
