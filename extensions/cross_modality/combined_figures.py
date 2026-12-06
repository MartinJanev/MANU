"""Render separate copies of the paper figures with complete extension runs."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

from common.datasets import load_splits
from evaluation import stats


LABELS = {
    "ext-sgmri": ("slices", "SGMRI-Qwen8B"),
    "ext-hulu": ("slices", "Hulu-Med7B"),
    "ext-nv": ("3d", "NV-Reason-CT"),
    "ext-photon": ("3d", "Photon-S1"),
    "ext-radsight": ("3d", "RadSight-4B"),
    "ext-clinfusion": ("3d", "ClinFusion-8B"),
}
REPO = Path(__file__).resolve().parents[2]


def render(original, extension, out, models):
    splits = load_splits(REPO / "splits.json")
    if not models or len(set(models)) != len(models) or not set(models) <= LABELS.keys():
        raise ValueError("Select distinct structured extension models")
    original, extension, out = (Path(p).resolve() for p in (original, extension, out))
    if original == extension or any(out.is_relative_to(p) for p in (original, extension)):
        raise ValueError("Use separate result roots and a new figure directory outside both")

    load_run = stats.load_run
    expected = {**stats.MODELS_3D, **stats.MODELS_SLICES, **stats.MODELS_REFERENCE}
    for name in expected:
        if not stats.complete(load_run(original, name, splits)):
            raise ValueError(f"Original brain cohorts incomplete: {name}")
    if stats.acquisition_baseline(original) is None:
        raise ValueError("Missing original acquisition-only baseline")
    groups = {"3d": dict(stats.MODELS_3D), "slices": dict(stats.MODELS_SLICES)}
    loaded = {}
    for name in models:
        receipt_path = extension / name / "paper_coverage.json"
        if not receipt_path.is_file():
            raise ValueError(f"Missing verified matched-round receipt in {extension}")
        receipt = json.loads(receipt_path.read_text())
        for key in (*stats.BRAIN, "ct_rate", "ms-flair"):
            dataset = key.removesuffix("-flair")
            record = receipt.get(key, {})
            if (record.get("patients") != len(splits["paper"][dataset])
                    or record.get("controls") != 1 or record.get("execution_errors") != 0):
                raise ValueError(f"Incomplete or technically failed condition: {name}/{key}")
        run = load_run(extension, name, splits)
        if not stats.complete(run):
            raise ValueError(f"Extension brain cohorts incomplete: {name}")
        if not any(stats.outcome(row.pred, row.error) == "answered"
                   for dataset in stats.BRAIN for row in run[dataset]):
            raise ValueError(f"No usable diagnosis in any brain cohort: {name}")
        loaded[name] = run
        group, label = LABELS[name]
        groups[group][name] = f"{label} (extension)"

    def load(root, name, split_map):
        return loaded[name] if name in loaded else load_run(root, name, split_map)

    out.mkdir(parents=True, exist_ok=False)
    # Only affect this figure invocation; never rewrite paper artifacts or statistics.
    with patch.multiple(stats, load_run=load, MODELS_3D=groups["3d"], MODELS_SLICES=groups["slices"]):
        stats.write_figures(original, out, splits)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--extension", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("models", nargs="+", choices=LABELS)
    args = p.parse_args()
    render(args.original, args.extension, args.out, args.models)


if __name__ == "__main__":
    main()
