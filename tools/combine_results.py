#!/usr/bin/env python3
"""The runs of one split as the input of the professor's evaluation/evaluate_detailed.py, one JSONL per prompting strategy:

  results/<split>.jsonl         every model in its own prompting mode; its FLAIR run is the dataset "ms_flair"
  results/<split>_qna.jsonl     the -qna runs   (his scripts keep zero shot and few shot in separate files the same way)
  results/<split>_prior.jsonl   the -prior runs

Reads every results/**/<model>/<split>/<model>_<tag>_processed.jsonl (results/archive/ excluded; the colleagues' runs in
results/colleague results/results/ are found too) and writes the records unchanged except:
  input.model_requested  = the results folder name without -qna, -prior or -flair (radfm-qna is a model's own name)
  input.metadata.dataset = the dataset's tag from the file name (healthy, brain_metastases, ms, ms_flair, ct_rate):
                           the colleagues' runs wrote ixi / multiple_sclerosis
  input.metadata.modality_subtype = T1C+ for MOLAB and FLAIR for MS FLAIR: the records call every brain scan T1
  input.metadata.axial_plane      = axial where the record has none: common.volume gives every model the axial layout
  api_response.latency_ms = from the run's _details.jsonl "seconds" when the record has none (runs before Dec 2026)
Blank-volume controls (_controls.jsonl) are not scans and are left out; error records stay in.

Usage: python3 -I tools/combine_results.py [--split paper|dev] [--results results]
"""
import argparse
import collections
import json
import sys
from pathlib import Path

MANU = Path(__file__).resolve().parent.parent
if str(MANU) not in sys.path:  # -I drops the script directory from sys.path
    sys.path.insert(0, str(MANU))

from common.datasets import DATASETS  # noqa: E402
from evaluation.evaluate import _read_jsonl, _tag_dataset  # noqa: E402


STRATEGIES = ("", "_qna", "_prior")
TRUE_SEQUENCE = {"brain_metastases": "T1C+", "ms_flair": "FLAIR"}  # as evaluation/stats.py expected_sequence


def split_name(folder, runs):
    """'lingshu-7b-qna' -> ('lingshu-7b', 'qna'); the suffix counts only when the shorter name is a run too."""
    base, _, suffix = folder.rpartition("-")
    return (base, suffix) if suffix in ("qna", "prior", "flair") and base in runs else (folder, "")


def combine(results, split):
    """[(strategy, model, tag, record)] of every scan record of the split, sorted by strategy, model, dataset file."""
    results, found, paths, out = Path(results), {}, [], []
    for path in sorted(results.rglob("*_processed.jsonl")):
        if ("archive" in path.relative_to(results).parts or path.parent.name != split
                or _tag_dataset(path.name) is None):
            continue
        folder = path.parent.parent
        if found.setdefault(folder.name, folder) != folder:
            sys.exit(f"model {folder.name} found twice: {found[folder.name]} and {folder}")
        paths.append(path)
    for path in paths:
        model, suffix = split_name(path.parent.parent.name, found)
        tag = DATASETS[_tag_dataset(path.name)]["tag"] + ("_flair" if suffix == "flair" else "")
        details = path.with_name(path.name[:-len("_processed.jsonl")] + "_details.jsonl")
        seconds = {d.get("image_path"): d.get("seconds") for d in _read_jsonl(details)} if details.exists() else {}
        for record in _read_jsonl(path):
            record["input"]["model_requested"] = model
            truth = record["input"]["metadata"]
            truth["dataset"] = tag
            truth["modality_subtype"] = TRUE_SEQUENCE.get(tag, truth.get("modality_subtype"))
            truth["axial_plane"] = truth.get("axial_plane") or "axial"
            api = record.setdefault("api_response", {})
            if api.get("latency_ms") is None and seconds.get(record["input"]["image_path"]) is not None:
                api["latency_ms"] = round(seconds[record["input"]["image_path"]] * 1000)
            out.append((f"_{suffix}" if suffix in ("qna", "prior") else "", model, tag, record))
    return sorted(out, key=lambda row: row[:2])  # stable: the datasets keep the order of their files


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="paper")
    ap.add_argument("--results", default=str(MANU / "results"))
    a = ap.parse_args()
    rows = combine(a.results, a.split)
    if not rows:
        sys.exit(f"no {a.split} runs under {a.results}")
    tags = [spec["tag"] for spec in DATASETS.values()] + ["ms_flair"]
    width = max(len(m) for _, m, _, _ in rows)
    for strategy in STRATEGIES:
        chosen = [row for row in rows if row[0] == strategy]
        out = Path(a.results) / f"{a.split}{strategy}.jsonl"
        with open(out, "w", encoding="utf-8") as f:
            for *_, record in chosen:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        counts = collections.Counter((m, t) for _, m, t, _ in chosen)
        print(f"{'model':<{width}}  " + "  ".join(f"{t:>16}" for t in tags))
        for model in sorted({m for m, _ in counts}):
            print(f"{model:<{width}}  " + "  ".join(f"{counts.get((model, t), ''):>16}" for t in tags))
        print(f"{len(chosen)} records -> {out}\n")


if __name__ == "__main__":
    main()
