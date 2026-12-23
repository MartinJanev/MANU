#!/usr/bin/env python3
"""Every run of one split in one JSONL: the input of evaluation/evaluate_detailed.py.

Reads every results/**/<model>/<split>/<model>_<tag>_processed.jsonl (results/archive/ excluded; the colleagues' runs in
results/colleague results/results/ are found too) and writes the records unchanged except:
  input.model_requested  = the results folder name (e.g. lingshu-7b-qna, medgemma-1.5-4b-flair)
  input.metadata.dataset = the dataset's tag from the file name (healthy, brain_metastases, ms, ct_rate):
                           the colleagues' runs wrote ixi / multiple_sclerosis
  api_response.latency_ms = from the run's _details.jsonl "seconds" when the record has none (runs before Dec 2026)
Blank-volume controls (_controls.jsonl) are not scans and are left out; error records stay in.

Usage: python3 -I tools/combine_results.py [--split paper|dev] [--results results] [--out results/all_<split>.jsonl]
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


def combine(results, split):
    """[(model, tag, record)] of every scan record of the split, sorted by model then dataset file."""
    results, found, out = Path(results), {}, []
    for path in sorted(results.rglob("*_processed.jsonl")):
        rel = path.relative_to(results).parts
        dataset = _tag_dataset(path.name)
        if "archive" in rel or path.parent.name != split or dataset is None:
            continue
        model = path.parent.parent.name
        if found.setdefault(model, path.parent.parent) != path.parent.parent:
            sys.exit(f"model {model} found twice: {found[model]} and {path.parent.parent}")
        tag = DATASETS[dataset]["tag"]
        details = path.with_name(path.name[:-len("_processed.jsonl")] + "_details.jsonl")
        seconds = {d.get("image_path"): d.get("seconds") for d in _read_jsonl(details)} if details.exists() else {}
        for record in _read_jsonl(path):
            record["input"]["model_requested"] = model
            record["input"]["metadata"]["dataset"] = tag
            api = record.setdefault("api_response", {})
            if api.get("latency_ms") is None and seconds.get(record["input"]["image_path"]) is not None:
                api["latency_ms"] = round(seconds[record["input"]["image_path"]] * 1000)
            out.append((model, tag, record))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="paper")
    ap.add_argument("--results", default=str(MANU / "results"))
    ap.add_argument("--out", help="default: <results>/all_<split>.jsonl")
    a = ap.parse_args()
    rows = combine(a.results, a.split)
    if not rows:
        sys.exit(f"no {a.split} runs under {a.results}")
    out = Path(a.out or Path(a.results) / f"all_{a.split}.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for _, _, record in rows:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    counts = collections.Counter((m, t) for m, t, _ in rows)
    tags = [spec["tag"] for spec in DATASETS.values()]
    width = max(len(m) for m, _ in counts)
    print(f"{'model':<{width}}  " + "  ".join(f"{t:>16}" for t in tags))
    for model in sorted({m for m, _ in counts}):
        print(f"{model:<{width}}  " + "  ".join(f"{counts.get((model, t), ''):>16}" for t in tags))
    print(f"{len(rows)} records -> {out}")


if __name__ == "__main__":
    main()
