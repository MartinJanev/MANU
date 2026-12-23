#!/usr/bin/env python3
"""Re-score saved answers after a parser fix, without the GPU.

Reads details.raw of every row in results/<model>/<split>/*_details.jsonl, parses it again with the adapter's
current code and rewrites the processed, controls and details files. The directory is copied to
results/archive/<model>/<split>_reparse_<time>/ first; run_info.json lists the re-score under "reparsed".

--values: after a fix in common.schema.normalize_values, any model: the saved details.raw_values are normalized
again (the answers are not re-parsed); error rows stay as they are.

Usage: python3 -I tools/reparse.py healthgpt-pro-27b|medgemma-1.5-4b dev|eval [--results results]
       python3 -I tools/reparse.py <any results folder name> <split> --values
       (needs the adapters' imports: numpy, nibabel, scipy, Pillow)
"""
import argparse
import datetime
import json
import shutil
import subprocess
import sys
from pathlib import Path

MANU = Path(__file__).resolve().parent.parent
if str(MANU) not in sys.path:  # -I drops the script directory from sys.path
    sys.path.insert(0, str(MANU))

from common.datasets import DATASETS  # noqa: E402
from common.runner import PredictionError, _read_jsonl  # noqa: E402
from common.schema import build_record, normalize_values  # noqa: E402


def _healthgpt(raw, dataset, details):
    from models.healthgptpro27b.run import answer_values

    # The saved eval/dev answers (jobs 2734 dev, 2762 and 2777 eval) are plain JSON of at most ~200 tokens, far below
    # max_new_tokens: none was cut off, whether or not the template opened a <think> (it did in 2777)
    obj, problems = answer_values(raw, cut_off=False)
    details["problems"] = problems
    if obj is None:  # as the adapter does now: an error record that keeps the raw answer
        raise PredictionError(f"no usable JSON in the answer ({', '.join(problems)})", details)
    return obj


def _medgemma(raw, dataset, details):
    from models.medgemma15.run import answer_values

    return answer_values(raw, dataset, details)


REPARSERS = {"healthgpt-pro-27b": _healthgpt, "medgemma-1.5-4b": _medgemma}


def _write_jsonl(path, rows):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False, default=repr) + "\n" for r in rows)
    tmp.replace(path)


def _commit():
    try:
        return subprocess.run(["git", "-C", str(MANU), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def reparse(results, model, split, values_only=False):
    """Re-score results/<model>/<split>; returns the backup directory."""
    reparser = None if values_only else REPARSERS[model]
    out_dir = Path(results) / model / split
    if not out_dir.is_dir():
        raise FileNotFoundError(out_dir)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = Path(results) / "archive" / model / f"{split}_reparse_{stamp}"
    shutil.copytree(out_dir, backup)
    info = json.loads((out_dir / "run_info.json").read_text(encoding="utf-8"))
    mode = info["mode"]

    for dataset, spec in DATASETS.items():
        details_path = out_dir / f"{model}_{spec['tag']}_details.jsonl"
        if not details_path.exists():
            continue
        records = {}  # image_path -> (file, index) of its processed or controls row
        files = {}
        for kind in ("processed", "controls"):
            path = out_dir / f"{model}_{spec['tag']}_{kind}.jsonl"
            files[path], _ = _read_jsonl(str(path))
            for i, row in enumerate(files[path]):
                records[row["input"]["image_path"]] = (path, i)
        details_rows, _ = _read_jsonl(str(details_path))
        changed = 0
        for detail in details_rows:
            image_path = detail["image_path"]
            if image_path not in records or (values_only and detail.get("error")):
                continue
            adapter_details = {k: v for k, v in detail["details"].items() if k != "raw_values"}
            error = None
            try:
                if values_only:
                    raw_values = detail["details"].get("raw_values") or {}
                else:
                    raw_values = reparser(adapter_details.get("raw", ""), dataset, adapter_details)
                values = normalize_values(dataset, raw_values)
            except PredictionError as e:
                raw_values, values, error = {}, {}, f"{type(e).__name__}: {e}"
                adapter_details = e.details
            path, i = records[image_path]
            old = files[path][i]
            new = build_record(model, dataset, mode, old["processing"]["row_index"], image_path,
                               old["input"]["metadata"], values, error,
                               latency_ms=old["api_response"].get("latency_ms"))
            new["timestamp"] = old["timestamp"]
            changed += new["output"] != old["output"]
            files[path][i] = new
            detail["details"] = {"raw_values": raw_values, **adapter_details}
            detail["error"] = error
        for path, rows in files.items():
            if path.exists():
                _write_jsonl(path, rows)
        _write_jsonl(details_path, details_rows)
        print(f"{dataset}: {changed} of {len(details_rows)} rows changed", flush=True)

    info.setdefault("reparsed", []).append({"time": datetime.datetime.now().isoformat(), "git_commit": _commit(),
                                            **({"values_only": True} if values_only else {})})
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return backup


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model", help=f"{' or '.join(sorted(REPARSERS))}; any results folder name with --values")
    ap.add_argument("split")
    ap.add_argument("--results", default=str(MANU / "results"))
    ap.add_argument("--values", action="store_true", help="only normalize the saved raw_values again")
    a = ap.parse_args()
    if not a.values and a.model not in REPARSERS:
        ap.error(f"{a.model} has no re-parser; use --values to normalize its saved raw_values again")
    backup = reparse(a.results, a.model, a.split, values_only=a.values)
    print(f"previous files copied to {backup}")


if __name__ == "__main__":
    main()
