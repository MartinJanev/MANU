# Protocol of the paper's runs

**Status: FROZEN at the tag `paper-freeze` (Mon 2026-11-23), after the dev runs (jobs 2896-2920). Only technical
problems seen on the dev patients changed it before the tag. After the tag nothing here, in `common/`, in `models/` or in
`splits.json` changes before the runs end; a forced change is listed under Deviations with its date and reason.

## Question

How well do openly available 3D-capable MLLMs produce a structured diagnostic record from 3D medical images, and
how does that depend on the model family and on the prompting strategy?

## Data (`splits.json`, split `paper`, drawn 2026-11-22)

| dataset | patients | truth | seen before the runs? |
|---|---|---|---|
| IXI | 120, random | normal | no: dev and pilot patients excluded |
| MOLAB | all 75, first scan by date | tumor, primary origin | yes: 30 in the pilot, 1 in dev, all 75 in the March runs |
| open_ms_data | all 30, T1; FLAIR as a separate condition | MS, subtype from its `patient_info.csv` | yes: 29 in the pilot, 1 in dev |
| CT-RATE | 30 without and 30 with a positive label | normal / abnormal | 30 of 60 in the pilot |

MOLAB and MS are whole cohorts, so they could not be kept unseen. The paper says so.

## Models

Eleven MLLMs and HLIP as a non-LLM reference (`evaluation/stats.py::MODELS`). No model is added after the freeze.

Validation gate, decided on dev only, before the freeze: (1) the model loads its weights completely, (2) it runs
without errors on every dev dataset, (3) its answers parse on at least one dataset, (4) its output is not identical
for a scan and a blank volume in every field, (5) where the adapter can run the authors' example (RadFM), that
example gives a sensible, image-dependent answer. A model that fails stays in the paper under failure modes as
"could not be validated". Diagnostic accuracy on dev is never a criterion.

## Validation on dev (2026-11-23)

All 25 dev jobs finished (exit 0). Criteria 1-4 hold for every model and condition. RadFM fails criterion 5: on its
authors' Quick_demo image and question ("Can you identify any visible signs of Cardiomegaly in the image?") it
answers "yes", and "yes" again to a blank image of the same size. RadFM is still run on the split paper and reported,
marked "could not be validated", and left out of the pairwise comparisons (`stats.NOT_VALIDATED`).

Seen on dev and reported as model behaviour, not changed: M3D-LaMed-Phi-3, M3D-LaMed-Llama-2 and Med-2E3 answer
"CT" for brain MRI; M3D-LaMed-Llama-2 picks the same option position in both orders; Fleming-VL's reasoning can
loop until the token limit; HealthGPT-Pro once answered only "T1".

Changed before the freeze, technical only: `parse_choice` reads a letter written with its own option ("**C.
T2-weighted**") and a first bold option, as MedGemma answers Q&A in explanatory prose (dev: 88 -> 121 of 126 answers
parsed; QoQ-Med-VL 135 -> 141 of 142; no other model's readings changed). Checked against MOLAB's data paper: the
published scans are the segmented post-contrast T1 series, whatever their series name says.

## Conditions

1. Native mode of every model on the four datasets, and on MS FLAIR.
2. Q&A for the six full-prompt models (`--task qna`).
3. Prior knowledge for the six full-prompt models on MOLAB and MS (`--task prior`).
4. One blank-volume control per model, condition and dataset.

The prompt is the same for every dataset. The only dataset-specific texts are the prior sentences (condition 3),
the Q&A follow-up questions for origin and MS subtype (separate calls that cannot influence the diagnosis
answer) and the chest question of CT-RATE, which is scored separately.

## Rules fixed in advance

- Unit: the patient (one scan each). An error, a null or an out-of-vocabulary answer is wrong and is never dropped.
- Q&A: the value is the first ask's; which option order is first alternates with a hash of the patient id.
- Several JSON objects for one scan: per field a strict majority, otherwise null.
- HLIP: mean probability per diagnosis group, renormalised.
- Primary outcome: balanced accuracy of `diagnosis_name` over IXI, MOLAB and MS T1.
- Interval: 95% percentile bootstrap, stratified by dataset, 10,000 resamples, seed 0.
- Comparisons: paired sign-flip permutation, 10,000 resamples, seed 0. Two families, each Holm-corrected:
  all 66 model pairs; the six Q&A vs. full-prompt pairs.
- Secondary: recall per dataset, accuracy, macro and weighted F1, confusion matrices; CT-RATE sensitivity,
  specificity and balanced accuracy; origin and subtype next to the majority class; descriptive fields as sanity
  checks; unparseable, abstained, top-answer share, order stability, blank answers.
- Not scored: `diagnosis_detailed` (no truth in these datasets), severity, and confidences (calibration is out of
  scope).
- Baselines: a constant answer (33.3%), and acquisition features only (`tools/site_baseline.py --split paper`).
- A run that is incomplete on a dataset is not scored there.

## What the results cannot show

- Each diagnosis is its own dataset, so a high score can be dataset recognition. No claim of disease detection in
  general (MR-RATE is future work).
- MS FLAIR has no negative FLAIR scans: it is a sensitivity only, outside the primary outcome.
- The 2D and 3D families differ in more than the encoder (training domain, interface, slice count): their
  comparison is descriptive.

## Deviations

2026-12-21, five models added after the freeze: ClinFusion-8B, Hulu-Med7B, Photon-S1, RadSight-4B and SGMRI-Qwen8B, run by a colleague on the split paper (`extensions/cross_modality/`, `results/colleague results/`). They are scored with the rules above, stand in every table and figure like the original models, and join the pairwise family, which grows from 66 to 136 pairs, so the corrected p-values of the original pairs change. Two of them are not matched runs. RadSight-4B: when an answer was cut off inside the JSON, a complete diagnosis before the break was accepted; this rule was written after its run (133 scans recovered). SGMRI-Qwen8B: short yes/no questions instead of the shared prompt. The colleague's handoff asks to keep these two outside the pairwise tests; open, to be decided. NV-Reason-CT failed its dev check and has no paper run.

2026-12-08, Prima aligned with the original models: no marker in the tables and figures, and it joins one Holm-corrected pairwise family over every validated model with a complete run (66 pairs instead of the pre-registered 55), so the p-values of the original pairs change. HLIP still beats every MLLM (largest Holm p 0.0066) and the three best MLLMs still do not differ (p = 1.0). Tables leave out a model that was never run.

2026-12-06, a model added after the freeze: Prima (MLNeurosurg/prima, 52 diagnosis heads, no text output), as a second reference classifier next to HLIP. It was not run before the freeze because its weights were not available. Input: one DICOM series per study for every dataset (MS: T1; MS FLAIR as its own condition, as for every model), because a second series only for MS would identify the dataset. On dev (job 4083) it called every real scan tumor and every blank volume normal; it runs on the split paper as it is, and that is reported. It is marked in every table and figure and left out of the pairwise comparisons, so the Holm-corrected family of the 55 pre-registered pairs is unchanged. A CT-RATE volume of more than 312 slices exceeds Prima's 5000-token limit and becomes an error record (counted as wrong).

2026-12-06, a scoring fix after the runs (code review F1, `reviews/2026-12_review.md`): `schema.normalize_values` stored the answer "multiple_sclerosis" (underscore) as null, so it counted as wrong. Underscore and space now match. The saved answers were normalized again without any rerun (`tools/reparse.py --values`); only Lingshu changed: MS FLAIR 0.0 -> 96.7% (29 of 30), and 14 prior answers whose diagnosis is not scored. Every other number in the tables is unchanged. Earlier files: `results/archive/lingshu-7b-flair/`, `results/archive/lingshu-7b-prior/`, `results/archive/paper_tables/`.

Main and second stage submitted together after the freeze (jobs 3037-3072). They ran between 23 and 29 Nov as the shared GPU became free: all 36 exit 0, every patient covered. Six answers became error records (MedGemma 1.5: 5 CT-RATE, 1 MOLAB prior), and 142 further full-prompt answers held no usable JSON (HealthGPT-Pro 102, mostly the one-word answer "T1"; Fleming-VL 40, mostly reasoning cut off at the token limit) and are stored with every field null. All of them count as wrong, as fixed above; MedGemma's answers without JSON were read as reports, as its adapter specifies. Nothing was rerun.
