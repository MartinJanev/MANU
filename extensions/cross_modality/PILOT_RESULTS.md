# Pilot results and figure guidance

**Keep the frozen paper figures and these development results separate.**
The paper's `evaluation/stats.py` loads a fixed model roster, accepts exactly
one record per patient in the frozen split, and requires complete coverage
of all three brain cohorts for the main figures. Its chest CT endpoint is
patient-level normal versus abnormal on 60 validation cases. The separate
CT pilot used four training-partition patients and asked about pleural
effusion and consolidation, not normal versus abnormal.

## Data available for a separate figure

[`ct_pilot_aggregate.csv`](ct_pilot_aggregate.csv) contains verified historical
counts for the matched chest CT cases. Plot `agreements` out of `questions`,
with the always-absent baseline and the single positive target clearly shown.
Two questions per scan are not eight independent patients. Do not label
this as clinical accuracy, sensitivity for chest CT, or report quality.
The models used the same cases and findings, but the answer formats differed.
Photon had two token-capped reports and some reports contradicted targeted
answers; RadSight missed the sole positive target. These counts are from the
original pilot harness, not the adapters in this PR.

For brain MRI, use a separate descriptive table for input type, cases
attempted, outputs generated, usable format, and observed discrepancies.
NeuroVFM generated three valid constrained reports, which does not establish
diagnostic agreement. A report cannot be converted to the paper's structured
diagnosis endpoint just to fill a missing bar. Separate runs on MRI and CT
also do not isolate modality effects from anatomy and task.

## Review before adding results

- `evaluation/stats.py` selects complete cohorts and compares models on
  matched patients. Do not copy pilot rows into `results/*/paper/` or expand
  the frozen roster. Seeing a model name in both tracks (e.g. LaMed Phi-3)
  does not make the runs interchangeable.
- The paper's full JSON and Q&A modes do not always offer the same labels.
  In chest Q&A, “Cannot be determined” and “Not a medical image” both map
  to null in the processed record. Distinguish these with the saved option
  and its order when inspecting Q&A details; do not infer abstention from
  a null alone. Parse failures are not deliberate abstentions, and an answer
  that changes under option reversal is instability, not an explicit
  “Not sure.” Keep changes to the question bank out of the frozen analysis.
- For any new aggregate, verify the case and prompt lists against the
  submission record and check every expected call. Label execution failures,
  parser failures and disagreeing answers separately; do not omit a failed
  call to raise agreement. Keep raw logs and restricted references private.

## November 27 follow-ups (collected December 6)

All nine Slurm jobs completed with exit `0:0`. We checked all 73 saved
per-call records against the corresponding run summaries. This establishes
generation, not correct answers. See [`nov27_followups.csv`](nov27_followups.csv)
for counts from the original pilot harness, not this PR's adapters.

- **Chest CT:** Hulu chose absent 8/8 times. LaMed also chose absent 8/8
  if an answer such as “B. absent” is accepted; none followed the
  letter-only instruction. Each matched 7/8 report-derived labels, missing
  the only positive target. SGMRI followed the requested format on 0/8
  questions; all eight outputs ended in an explicit `A` (present), which
  would match 1/8 if extracted separately. ClinFusion chose absent on all
  six questions for its three remaining patients; those six references were
  negative. NeuroVFM produced 4/4 valid native JSON reports, but three
  named the wrong body region in the exam type.
- **Brain MRI transfer:** On three single-series inputs (one from each
  cohort), NV gave no valid option letters, Photon chose “Normal” three
  times, RadSight chose “Other or indeterminate” three times, and
  ClinFusion chose that option twice and “Tumor” once. The last option
  combines two meanings and is not an explicit abstention measure.

`letter_only_answers` accepts a single allowed option letter with optional
trailing punctuation. Question counts are left blank for report-only runs.
Report token caps and schema validity do not measure diagnostic correctness.

## Matched second round

Start with one structured adapter on the shared `dev` cases and blank
controls. If it passes the documented validation gate, use the identical
paper cases, prompts, controls and current scoring, with a separate output
root and a recorded post-freeze roster addition. Validate that its records
pass the existing completeness and one-row-per-patient checks before plotting
it beside the original results. Keep the original figures and tables intact.
Do not add NeuroVFM to the diagnosis figures without agreeing on a diagnosis
task and validation plan first. Access to the existing paper data and private
references is a prerequisite.

To avoid a separate scheduling round trip, `--matched-round` runs dev
diagnostics and the opted-in full-JSON paper evaluation in the same allocation,
including separate MS FLAIR and blank controls. Run the identical command
with `--check-inputs` on the login node first. It must resolve every scan
and CT label before the job can load weights; it is not a byte-for-byte
comparison with the original data. Verify acquisition provenance separately.
The launcher records dev execution problems, lack of a usable diagnosis,
and lack of a populated real/blank field difference as validation findings,
without suppressing paper predictions. Model-load failures and missing
records still make a run incomplete. Unparseable paper answers count as
wrong under the original scoring rules. Runs without validated results remain pending.
Check any applicable author example separately. Run in a fresh result root
per model and bring the resulting `ext-<model>` directories together.

To reproduce the combined report from the 9 December handoff, run from
the repository root with NumPy, SciPy, nibabel, Pillow and Matplotlib installed.
Choose new output directories on each run. Omit `--tables` for figures only.

```bash
python -m extensions.cross_modality.combined_figures \
  --original results --extension results/MANU-matched-results-2026-12-09/results \
  --out paper/matched/figures --tables paper/matched/tables \
  ext-clinfusion ext-hulu ext-photon
```

The command checks the original brain cohorts and acquisition baseline,
rechecks saved dev predictions and blank controls, and verifies paper
coverage against each receipt. Hulu and Photon predate the validation
status field, so their saved dev records establish the result. New models
also require an explicit passing status. A pending selection stops generation
before any output is written. The [matched summary](MATCHED_RESULTS.md)
lists the eligible models and the analyses that include them.
