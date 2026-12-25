# MANU: can 3D medical AI models read a brain MRI?

This project tests whether today's medical multimodal language models (models that take a scan and answer in
text) can tell normal brain MRI from brain with a disease. Each model is shown a scan and asked for a structured
report: imaging modality, sequence, whether it is normal, and the diagnosis. Its answers are then scored against
the known truth.

| dataset | what it contains | correct answer |
|---|---|---|
| [IXI](https://brain-development.org/ixi-dataset/) | healthy volunteers | normal |
| MOLAB | patients with brain metastases | tumor |
| [open_ms_data](https://github.com/muschellij2/open_ms_data) | patients with multiple sclerosis | multiple sclerosis |
| [CT-RATE](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE) | chest CT (a control outside the brain) | from its labels file |

We also give every model a **blank volume** with the same question. If a model gives the same answer to the
blank as to the real scan, it is not looking at the image.

## Results

From the `paper` split: 285 patients, one scan each (IXI 120, MOLAB 75, MS 30, CT-RATE 60), plus FLAIR for the 30
MS patients. All 36 runs finished between 23 and 29 Nov 2026 and cover every patient. The rules were fixed before
the runs in [`evaluation/PROTOCOL.md`](evaluation/PROTOCOL.md), and `evaluation/stats.py` writes every table and figure.

Seven additional checkpoints are available in the separate
[cross-modality development extension](extensions/cross_modality/README.md).
The colleagues' runs (ClinFusion-8B, Hulu-Med7B, Photon-S1, RadSight-4B, SGMRI-Qwen8B) are in
`results/colleague results/results/` and are scored by `evaluation/stats.py` like every other model, pairwise tests
included. NV-Reason-CT failed its dev check and is listed as TBD until its rerun
([matched report](extensions/cross_modality/MATCHED_RESULTS.md)).

How to read it:
- **bal.acc** (balanced accuracy) across IXI, MOLAB and MS T1, with its 95% interval. Guessing gives 33.3%.
- The four middle columns are the share of patients given the right diagnosis in each dataset.
- **chest CT**: balanced accuracy of normal versus abnormal on CT-RATE. Guessing gives 50%.

### Model status

| model | bal.acc [95% CI] | IXI | MOLAB | MS T1 | MS FLAIR | chest CT | what it does |
|---|---|---|---|---|---|---|---|
| hlip (reference, not an LLM) | 69.4 [62.8, 76.1] | 80.8 | 90.7 | 36.7 | 60.0 | 60.0 | best model; blank → MS |
| qwen3-vl-8b | 46.2 [42.7, 49.8] | 100 | 38.7 | 0 | 13.3 | 61.7 | mostly answers "normal" |
| medgemma-1.5-4b | 44.2 [38.1, 50.6] | 83.3 | 29.3 | 20.0 | 96.7 | 36.7 | Q&A answers change when options are reversed (4% stable) |
| lingshu-7b | 44.1 [40.4, 47.8] | 97.5 | 34.7 | 0 | 96.7 | 0.0 | mostly "normal"; no diagnosis on chest CT |
| m3d-lamed-llama2 | 40.3 [33.6, 46.9] | 70.8 | 0 | 50.0 | 36.7 | 25.0 | picks an option position, not an option |
| fleming-vl-8b | 37.7 [35.0, 40.6] | 98.3 | 14.7 | 0 | 0 | 56.7 | reasoning loops in 10.7% of answers |
| qoq-med-vl-7b | 35.2 [32.7, 37.6] | 10.8 | 94.7 | 0 | 0 | 43.3 | mostly answers "tumor" |
| healthgpt-pro-27b | 32.7 [28.0, 37.3] | 34.2 | 64.0 | 0 | 63.3 | 81.7 | answers only "T1" for 44% of brain scans; 45.1 in Q&A |
| radfm-qna | 18.3 [15.3, 21.4] | 55.0 | 0 | 0 | 0 | 1.7 | not validated: same answer to its demo image and a blank |
| med-2e3 | 12.5 [8.8, 16.6] | 27.5 | 6.7 | 3.3 | 3.3 | 48.3 | calls brain MRI "CT" and "stroke" |
| m3d-lamed-phi3 | 7.3 [4.4, 10.4] | 12.5 | 9.3 | 0 | 0 | 50.0 | calls brain MRI "CT" and "stroke" |
| braingemma3d | 3.4 [1.6, 5.6] | 7.5 | 2.7 | 0 | 0 | 35.0 | "other abnormalities" for almost every scan |
| prima (reference, added after the freeze) | 30.7 [28.4, 32.4] | 0 | 92.0 | 0 | 13.3 | 35.0 | "tumor" for 92% of brain scans, "normal" for blanks; 8 scans too large for its tokenizer |

Two things limit what any score can mean:
- **FLAIR.** MS is the only dataset with FLAIR scans (IXI has none, MOLAB is T1 with contrast). A model that says
  "MS" whenever it sees FLAIR scores the same as one that actually finds the lesions.
- **Dataset recognition.** Acquisition details alone (voxel spacing, volume shape, intensities) identify the
  dataset, and so the diagnosis, for 92.4% of patients (`tools/site_baseline.py`). A model can score partly by
  recognising the scanner rather than the disease.

The pilot (split `eval`, 30 patients per dataset, 21 Nov) is superseded: its prompt differed per dataset, its images
were stretched and its MS subtype labels were wrong. Do not cite its numbers.

## How it works

Every model gets a small **adapter** in `models/<model>/run.py` that loads the model and turns one scan into an
answer. Everything else is shared, in `common/`:

1. load the scan in one fixed orientation with square pixels (`common/volume.py`);
2. ask the same question for every dataset, so the wording gives nothing away (`common/prompts/`, `common/qna.py`);
3. parse the free-text answer into fixed fields (`common/parse.py`, `common/schema.py`);
4. save one record per scan; a crashed or interrupted job resumes where it stopped (`common/runner.py`).

`evaluation/evaluate.py` then turns the saved answers into the per-model tables, confusion matrices and
blank-volume agreement. `evaluation/stats.py` writes the tables and figures for the paper.

```
common/        shared pipeline: runner, datasets, volume loading, prompts, parsing, Q&A bank
models/        one folder per model: run.py (adapter), env.sh, requirements.txt, NOTES.md
jobs/          SLURM job, environment setup, run_all.sh for a whole stage of runs
evaluation/    evaluate.py, stats.py, PROTOCOL.md
tools/         cluster sync, re-scoring, split drawing, site baseline
data_tools/    dataset download and checks (comments in Macedonian)
reference/     earlier results from colleagues, in the same record format (not in git)
containers/    container definitions (the built images live on the cluster only)
tests/         runs without a GPU or model weights
results/       outputs, one folder per model and split (not in git)
```

## Running it

The models run on a SLURM GPU cluster inside Singularity containers. A laptop is enough for the code, the tests
and the scoring. You need [uv](https://docs.astral.sh/uv/); nothing else has to be installed.

**Tests** (no GPU, no weights):

```
uv run -q --no-project --python 3.11 --with pytest,numpy,nibabel,scipy,pillow python -m pytest -q tests
```

**On the cluster login node**, once per model (downloads the weights and installs its packages):

```
bash jobs/setup_env.sh <model>
```

Then a short test on the `dev` patients, and the real run after it:

```
sbatch -J <model> jobs/run_model.sh <model> --split dev --controls
sbatch -J <model> jobs/run_model.sh <model> --split paper --controls
```

`<model>` is the folder name under `models/` (e.g. `healthgptpro27b`). `--controls` adds the blank-volume runs.
`bash jobs/run_all.sh dev|main|second` submits each block as one array job (`--array=0-N%1`, one model per task,
one at a time); `DRY_RUN=1` in front prints the commands without submitting. By hand, for any set of models:
`sbatch --array=0-2%1 -J <name> jobs/run_model.sh hlip,lingshu7b,qwen3vl8b <runner args...>`.

**Scoring**, back on the laptop:

```
uv run -q --no-project --python 3.11 --with numpy,nibabel,scipy,pillow python -I evaluation/evaluate.py --split paper
python3 -I tools/combine_results.py --split paper   # one file per prompting strategy (fetch_results.sh runs it)
uv run -q --no-project --python 3.11 --with numpy,pandas,scikit-learn,scipy,statsmodels,matplotlib \
    python -I evaluation/evaluate_detailed.py          # about 6 minutes
uv run -q --no-project --python 3.11 --with numpy,pandas,matplotlib,seaborn python -I evaluation/create_plots.py
```

`evaluate_detailed.py` is the professor's evaluator (macro-F1, balanced accuracy with CIs, per-class P/R/F1,
ECE/Brier, latency, confusion matrices), and `create_plots.py` draws his plots from its output. Our changes are listed at
the top of both files and marked `MANU:`. The input is one file per prompting strategy: `results/paper.jsonl` (every model
in its own prompting mode), `paper_qna.jsonl` and `paper_prior.jsonl`. For each `<file>` the evaluator writes
`results/all_<file>.csv` (IXI, MOLAB and MS T1 together), `results/<dataset>_<file>.csv` and PDFs in
`results/confusion_matrix/`; the plots go to `results/plots/`. CT-RATE has no ground-truth class, so it is in the combined
file but not in these CSVs (`evaluate.py` scores it).

### Reruns and resuming

Submitting the same job again **resumes**: scans that already have an answer are skipped and failed ones are
retried. So a job killed half-way should be resubmitted as it was.

To start over (after changing code, prompts or packages), add `--fresh`. The old results are moved to
`results/archive/<model>/<split>_<start time>/` first, so nothing is lost. Decoding is deterministic, so
rerunning an unchanged setup gives the same answers; there is no point repeating a run without changing something.

### Re-scoring without the GPU

After a fix to the answer parser, re-score the saved answers instead of running the model again (old files are
copied to `results/archive/` first):

```
uv run -q --no-project --python 3.11 --with numpy,nibabel,scipy,pillow python -I tools/reparse.py <model> <split>
```

This works for `healthgpt-pro-27b` and `medgemma-1.5-4b`.

### Moving files to and from the cluster

With the VPN on:

```
bash tools/sync_to_cluster.sh     # code to the cluster; never deletes there (RSYNC_DRY=1 for a dry run)
bash tools/fetch_results.sh       # results back to ./results/, keeping local files that are newer
```

## Splits

`splits.json` is the only place that says which patients are used:

| split | IXI | MOLAB | MS | CT-RATE | purpose |
|---|---|---|---|---|---|
| `dev` | 1 | 1 | 1 | 1 | quick check that a model runs |
| `eval` | 30 | 30 | 29 | 30 | the pilot above; kept only for reference |
| `paper` | 120 | 75 | 30 | 60 | the paper's comparison, one scan per patient |

Results from `eval` and `paper` were produced with different prompts and preprocessing, so they must never be
compared with each other.

## Adding a model

Create `models/<name>/` with `__init__.py`, `run.py`, `requirements.txt` (every package pinned), `env.sh` and
`NOTES.md` (sections Setup / Dev run / Eval run / Pitfalls, with the sources you followed and anything you did
differently). Add `tests/adapters/test_<name>.py`, which fakes the model calls so the test needs no weights.
`tests/test_jobs.py` checks that nothing is missing.
