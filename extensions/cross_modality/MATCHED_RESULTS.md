# Matched benchmark extension

**Pending validation** — RadSight-4B, SGMRI-Qwen8B and NV-Reason-CT.
They have no scores, answer distributions or ranks in this benchmark.

The 9 December handoff under `results/` contains three validated post-freeze
runs. Each run contains one record per
patient on IXI T1 (120), MOLAB (75), MS T1 (30), and chest CT (60), plus the
separate MS FLAIR condition (30). Each run also recorded five blank controls.
The full-JSON prompt and target-label scoring are shared with the original
benchmark. The adapters retain their documented model-specific preprocessing.

| Model (job) | Dev validation | Brain balanced accuracy [95% CI] | IXI | MOLAB | MS T1 | MS FLAIR | Chest CT balanced accuracy | Scan parse / execution errors |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ClinFusion-8B (4223) | Passed | 53.72% [49.78, 57.39] | 95.83% | 65.33% | 0.00% | 13.33% | 56.67% | 2 / 0 |
| Hulu-Med7B (4117) | Passed | 33.33% [33.33, 33.33] | 0.00% | 100.00% | 0.00% | 93.33% | 50.00% | 0 / 0 |
| Photon-S1 (4120) | Passed | 26.00% [23.33, 28.61] | 76.67% | 1.33% | 0.00% | 0.00% | 31.67% | 0 / 0 |

The brain score averages recall across the three T1 cohorts. FLAIR is a
separate MS-only condition; chest CT is normal versus abnormal. Hulu's
33.33% is the constant-answer baseline, and its high FLAIR recall cannot
establish that it detects lesions. Parse and execution errors count as wrong
and stay in the denominator. ClinFusion's two parse errors occurred on chest CT.

The [scores](matched_results.csv) and [answer counts](matched_answers.csv)
were recomputed from the saved paper predictions and agree with the local
handoff. The extension independently staged the documented scans and scoring
metadata. Scan hashes were not checked against the original staging copy.
The secondary MOLAB origin metadata was reconstructed from the official
clinical table.

[Generate combined tables and figures](PILOT_RESULTS.md#matched-second-round)
to see the three extensions alongside the original models. They contribute to
the main, descriptive and failure-mode tables and the brain accuracy and
answer figures. The fine-grained fields, prompting comparisons and original
pairwise tests retain their original rosters. Earlier pilots are separate.
