"""Run an extension model on dev, or an explicit matched round with dev diagnostics."""
import argparse
import json
import os
from pathlib import Path

from common import runner
from common.datasets import find_scans, ground_truth, load_splits, patient_id
from common.parse import parse_json_answer
from common.schema import full_prompt, normalize_values, slice_preface
from extensions.cross_modality.prepare_source import PINS, SOURCE_RECEIPT

MODELS = {
    "sgmri": ("SpatialGroundingVQA/Qwen3-VL-8B-SGMRIVQA", "006aa50811a7d70bb3d40704b93cf5f2aae2ecd3"),
    "hulu": ("ZJU-AI4H/Hulu-Med-7B", "258594714a0d3835eb2c9e4cc165a4242e606d71"),
    "nv": ("nvidia/NV-Reason-CT", "386b93e034983f6c1fc841a43833a1b6a0cd9c13"),
    "photon": ("Alibaba-DAMO-Academy/Photon-S1", "785376939e3d42a16a9aa523fef7471119901801"),
    "radsight": ("unstoppableljq/RadSight-4B", "0175f8ae838d5276955d4897ad9f7deb25e01965"),
    "clinfusion": ("Alibaba-DAMO-Academy/ClinFusion-8B", "884c6ad8c3a970080640daca72deb2d216482aa5"),
    "neurovfm": ("mlinslab/neurovfm-llm", "814dbd11f0748acac49e98edee531a9b0ca7037b"),
}
EXTRA_PATHS = {
    "photon": ("source",), "radsight": ("source", "siglip"),
    "clinfusion": ("source", "qwen", "dinov2", "convnext"), "neurovfm": ("source",),
}
REPO = Path(__file__).resolve().parents[2]


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=MODELS)
    p.add_argument("--assets", required=True, type=Path, help="JSON with local, reviewed asset directories")
    p.add_argument("--results", required=True, type=Path, help="new local run directory (no resume)")
    p.add_argument("--data", default="/data")
    p.add_argument("--reference", default="/reference")
    p.add_argument("--datasets", default=",".join(runner.DATASETS))
    p.add_argument("--controls", action="store_true")
    p.add_argument("--ms-flair", action="store_true")
    p.add_argument("--task", choices=("full", "qna"), default=None)
    p.add_argument("--matched-round", action="store_true",
                   help="preflight inputs, then run full JSON dev and paper with separate FLAIR and controls")
    p.add_argument("--check-inputs", action="store_true", help="verify matched inputs without loading weights")
    args = p.parse_args(argv)
    datasets = args.datasets.split(",")
    if len(set(datasets)) != len(datasets) or not set(datasets) <= set(runner.DATASETS):
        p.error(f"--datasets must be distinct keys from {', '.join(runner.DATASETS)}")
    if args.ms_flair and datasets != ["ms"]:
        p.error("--ms-flair requires --datasets ms")
    if args.model == "neurovfm" and args.task:
        p.error("NeuroVFM only supports its native constrained report, not full/Q&A")
    if args.matched_round and (args.model == "neurovfm" or args.task not in (None, "full")
                               or args.ms_flair or tuple(datasets) != tuple(runner.DATASETS)):
        p.error("--matched-round requires a structured model, full JSON, and all datasets with automatic FLAIR")
    if args.check_inputs and not args.matched_round:
        p.error("--check-inputs requires --matched-round")
    return args


def read_assets(path, kind):
    cfg = json.loads(path.read_text())
    keys = {"model", "revision", *EXTRA_PATHS.get(kind, ())}
    if not isinstance(cfg, dict) or set(cfg) != keys or cfg["revision"] != MODELS[kind][1]:
        raise ValueError(f"{kind} assets must contain {sorted(keys)} and the documented revision")
    out = {}
    for key in keys - {"revision"}:
        asset = Path(cfg[key]).expanduser()
        if not asset.is_absolute() or not asset.is_dir():
            raise ValueError(f"{key} must be an existing absolute directory")
        out[key] = asset
    if "source" in out:
        receipt = json.loads((out["source"] / SOURCE_RECEIPT).read_text())
        if receipt != {"model": kind, "upstream_revision": PINS[kind][1]}:
            raise ValueError(f"Prepare the pinned {kind} source with prepare_source first")
    return out


class StructuredAdapter:
    mode = "full_json"

    def __init__(self, kind, backend):
        self.name = f"ext-{kind}"
        self.model_id = "@".join(MODELS[kind])
        self.backend = backend
        self.slices = kind in ("sgmri", "hulu")

    def load(self):
        if not getattr(self, "_loaded", False):
            self.backend.load()
            self._loaded = True

    def asker(self, scan, volumes):
        def ask(prompt):
            if self.slices:
                prompt = slice_preface() + prompt
            text, _ = self.backend.generate(scan, volumes, prompt, 128)
            return text, None
        return ask

    def predict(self, scan, volumes):
        prompt = full_prompt(scan.dataset)
        if self.slices:
            prompt = slice_preface() + prompt
        text, detail = self.backend.generate(scan, volumes, prompt, 512)
        values, problems = parse_json_answer(text)
        detail = dict(detail, prompt=prompt, raw_text=text, problems=problems)
        if values is None or not any(v is not None for v in normalize_values(scan.dataset, values).values()):
            raise runner.PredictionError("No usable full JSON answer", detail)
        return values, detail


def check_inputs(args, splits):
    """Resolve every case and validate scoring metadata before allocating a model."""
    counts = {}
    for split in ("dev", "paper"):
        for dataset, flair in [(d, False) for d in runner.DATASETS] + [("ms", True)]:
            scans = find_scans(args.data, dataset, split, splits, ms_flair=flair)
            if set(s.patient for s in scans) != set(splits[split][dataset]):
                raise ValueError(f"Incomplete {split}/{dataset} roster")
            for scan in scans:
                for filename in scan.files:
                    with open(filename, "rb") as stream:
                        if not stream.read(1):
                            raise ValueError(f"Empty scan: {filename}")
                meta = ground_truth(scan, args.reference, args.data)
                if dataset == "ct_rate" and not isinstance(meta.get("abnormalities"), list):
                    raise ValueError(f"Missing CT-RATE reference label: {scan.image_path}")
            counts[f"{split}/{dataset}" + ("-flair" if flair else "")] = len(scans)
    return counts


def validate_dev(dev_t1, dev_flair, splits):
    """Check saved runner records, not Slurm's exit status."""
    any_diagnosis, any_difference = False, False
    issues = []
    for folder, datasets in ((dev_t1, runner.DATASETS), (dev_flair, {"ms": runner.DATASETS["ms"]})):
        for dataset, cfg in datasets.items():
            groups = []
            for suffix in ("processed", "controls"):
                path, = folder.glob(f"*_{cfg['tag']}_{suffix}.jsonl")
                with path.open() as stream:
                    rows = [json.loads(line)["output"] for line in stream if line.strip()]
                if len(rows) != (1 if suffix == "controls" else len(splits["dev"][dataset])):
                    raise ValueError(f"Incomplete dev {dataset} {suffix}")
                failed = [r.get("error") or "unknown error" for r in rows if r["status"] != "success"]
                # The published dev gate allows parse failure in some cohorts, but not runtime/input failures.
                if any(not error.startswith("PredictionError:") for error in failed):
                    issues.append(f"Dev execution/input failure for {folder.parent.name}/{dataset} {suffix}")
                values = [{k: v for k, v in (r.get("parsed_response") or {}).items() if k != "scan_name"}
                          for r in rows]
                groups.append(values)
            (real, blank) = groups
            any_diagnosis |= any(r.get("diagnosis_name") is not None for r in real)
            any_difference |= any(any(v is not None and v != blank[0].get(k) for k, v in r.items()) and
                                  any(v is not None for v in blank[0].values()) for r in real)
    if not any_diagnosis:
        issues.append("No usable dev diagnosis")
    if not any_difference:
        issues.append("No comparable real/blank field difference")
    return issues


def matched_round(adapter, args, splits):
    opts = dict(data_dir=args.data, reference_dir=args.reference, results_dir=args.results,
                splits=splits, controls=True)
    dev = runner.run(adapter, "dev", list(runner.DATASETS), **opts)
    flair = runner.run(adapter, "dev", ["ms"], ms_flair=True, **opts)
    issues = validate_dev(dev, flair, splits)
    status = "not_validated" if issues else "passed"
    (args.results / "dev_gate.json").write_text(json.dumps({"status": status, "issues": issues}) + "\n")
    print(f"Dev validation: {status}; continuing to paper with unchanged scoring", flush=True)
    paper = runner.run(adapter, "paper", list(runner.DATASETS), **opts)
    paper_flair = runner.run(adapter, "paper", ["ms"], ms_flair=True, **opts)
    coverage = verify_paper_records(paper, paper_flair, splits)
    coverage["dev_validation"] = {"status": status, "issues": issues}
    (paper.parent / "paper_coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")


def verify_paper_records(paper, flair, splits):
    """Validate output coverage and count failures without dropping them."""
    coverage = {}
    for folder, datasets in ((paper, runner.DATASETS), (flair, {"ms": runner.DATASETS["ms"]})):
        for dataset, cfg in datasets.items():
            wanted = set(splits["paper"][dataset])
            records, = folder.glob(f"*_{cfg['tag']}_processed.jsonl")
            control, = folder.glob(f"*_{cfg['tag']}_controls.jsonl")
            rows = [json.loads(line) for line in records.read_text().splitlines() if line.strip()]
            controls = [json.loads(line) for line in control.read_text().splitlines() if line.strip()]
            patients = [patient_id(dataset, row["input"]["image_path"]) for row in rows]
            if len(patients) != len(wanted) or set(patients) != wanted or len(controls) != 1:
                raise ValueError(f"Paper result coverage mismatch: {folder.parent.name}/{dataset}")
            failures = {"parse_errors": 0, "execution_errors": 0}
            for row in rows + controls:
                if row["output"]["status"] == "success":
                    continue
                error = row["output"].get("error") or ""
                key = "parse_errors" if error.startswith("PredictionError:") else "execution_errors"
                failures[key] += 1
            coverage[dataset + ("-flair" if folder == flair else "")] = {
                "patients": len(patients), "controls": 1, **failures,
            }
    return coverage


def main(argv=None):
    args = parse_args(argv)
    assets = read_assets(args.assets, args.model)
    splits = load_splits(REPO / "splits.json") if args.matched_round else None
    counts = check_inputs(args, splits) if args.matched_round else None
    if args.check_inputs:
        print(json.dumps(counts, sort_keys=True))
        return
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_DATASETS_OFFLINE="1", TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(key, None)
    os.environ["ATTENTION_BACKEND"] = "TORCH_SDPA"
    from extensions.cross_modality.backends import Native, NeuroVFM, Slices

    if args.model == "neurovfm":
        adapter = NeuroVFM(assets, "@".join(MODELS["neurovfm"]))
    else:
        cls = Slices if args.model in ("sgmri", "hulu") else Native
        adapter = StructuredAdapter(args.model, cls(args.model, assets))
    args.results.mkdir(mode=0o700, parents=True, exist_ok=False)
    (args.results / "extension_config.json").write_text(json.dumps({
        "model": adapter.model_id,
        "split": "dev_then_paper" if args.matched_round else "dev",
        "task": args.task or adapter.mode,
        "assets": {k: str(v) for k, v in assets.items()},
        "revision_verified_by_runner": False,
    }, indent=2) + "\n")
    if args.matched_round:
        matched_round(adapter, args, splits)
        return
    forwarded = ["--split", "dev", "--splits", str(REPO / "splits.json"),
                 "--datasets", args.datasets, "--data", args.data,
                 "--reference", args.reference, "--results", str(args.results)]
    if args.controls:
        forwarded.append("--controls")
    if args.ms_flair:
        forwarded.append("--ms-flair")
    if args.task:
        forwarded.extend(("--task", args.task))
    runner.main(adapter, forwarded)


if __name__ == "__main__":
    main()
