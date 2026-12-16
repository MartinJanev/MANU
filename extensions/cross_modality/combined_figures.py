"""Render separate paper figures and optional tables with validated extension runs."""
import argparse
import json
from pathlib import Path

from common.datasets import load_splits
from evaluation import stats
from extensions.cross_modality.run import validate_dev, verify_paper_records


LABELS = {
    "ext-sgmri": ("slices", "SGMRI-Qwen8B"),
    "ext-hulu": ("slices", "Hulu-Med7B"),
    "ext-nv": ("3d", "NV-Reason-CT"),
    "ext-photon": ("3d", "Photon-S1"),
    "ext-radsight": ("3d", "RadSight-4B"),
    "ext-clinfusion": ("3d", "ClinFusion-8B"),
}
REPO = Path(__file__).resolve().parents[2]


def load_extension(root, name, splits):
    folder, flair = root / name, root / f"{name}-flair"
    receipt_path = folder / "paper_coverage.json"
    if not receipt_path.is_file():
        raise ValueError(f"Pending validation for {name}: missing matched-round receipt")
    receipt = json.loads(receipt_path.read_text())
    # The first two jobs predate the dev_validation field. Recheck their saved dev
    # outputs too, without assuming that a missing status means a pass.
    legacy = name in {"ext-hulu", "ext-photon"} and "dev_validation" not in receipt
    if not legacy and receipt.get("dev_validation", {}).get("status") != "passed":
        raise ValueError(f"Pending validation for {name}")
    issues = validate_dev(folder / "dev", flair / "dev", splits)
    if issues:
        raise ValueError(f"Pending validation for {name}: {issues}")
    coverage = verify_paper_records(folder / "paper", flair / "paper", splits)
    for condition, counts in coverage.items():
        if receipt.get(condition) != counts:
            raise ValueError(f"Coverage mismatch: {name}/{condition}")
    run = stats.load_run(root, name, splits)
    flair_run = stats.load_run(root, f"{name}-flair", splits)
    if not stats.complete(run) or "ct_rate" not in run or "ms" not in flair_run:
        raise ValueError(f"Extension records incomplete: {name}")
    if stats.chest(run)["n"] != len(splits["paper"]["ct_rate"]):
        raise ValueError(f"Missing CT labels: {name}")
    return stats.Extension(*LABELS[name], run, flair_run, stats.blank_answers(root, name))


def render(original, extension, out, models, tables=None):
    splits = load_splits(REPO / "splits.json")
    if not models or len(set(models)) != len(models) or not set(models) <= LABELS.keys():
        raise ValueError("Select distinct structured extension models")
    original, extension, out = (Path(p).resolve() for p in (original, extension, out))
    targets = [out] if tables is None else [out, Path(tables).resolve()]
    if original == extension or any(t.is_relative_to(p) for t in targets for p in (original, extension)):
        raise ValueError("Use separate result roots and output directories outside both")
    if any(t.exists() for t in targets) or len(set(targets)) != len(targets):
        raise ValueError("Use new, distinct output directories")

    for name in stats.MODELS:
        if not stats.complete(stats.load_run(original, name, splits)):
            raise ValueError(f"Original brain cohorts incomplete: {name}")
    if stats.acquisition_baseline(original) is None:
        raise ValueError("Missing original acquisition-only baseline")
    loaded = {name: load_extension(extension, name, splits) for name in models}
    stats.write_figures(original, out, splits, loaded)
    if tables is not None:
        stats.write_tables(original, targets[1], splits, loaded)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--extension", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tables", type=Path, help="also write combined LaTeX tables here")
    p.add_argument("models", nargs="+", choices=LABELS)
    args = p.parse_args()
    render(args.original, args.extension, args.out, args.models, args.tables)


if __name__ == "__main__":
    main()
