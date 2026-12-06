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

The November 27 gap-filling jobs are not included in the CSV: their current
accounting and output files have not yet been verified. Missing evidence is
not a failed run or a zero score.
