# Matched benchmark extension

Status checked **9 December 2026, 11:38 CET**. Three post-freeze runs are
complete and scored. For each, the shared scorer accepted one record per
patient on IXI T1 (120), MOLAB (75), MS T1 (30), and chest CT (60), plus the
separate MS FLAIR condition (30). Each run also recorded five blank controls.
The full-JSON prompt and target-label scoring are shared with the original
benchmark. The adapters retain their documented model-specific preprocessing.

| Model | Brain balanced accuracy [95% CI] | IXI | MOLAB | MS T1 | MS FLAIR | Chest CT balanced accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Hulu-Med7B | 33.33% [33.33, 33.33] | 0.00% | 100.00% | 0.00% | 93.33% | 50.00% |
| Photon-S1 | 26.00% [23.33, 28.61] | 76.67% | 1.33% | 0.00% | 0.00% | 31.67% |
| ClinFusion-8B | 53.72% [49.78, 57.39] | 95.83% | 65.33% | 0.00% | 13.33% | 56.67% |

The brain score averages recall across the three T1 cohorts. FLAIR is a
separate MS-only condition; chest CT is normal versus abnormal. Hulu's
33.33% is the constant-answer baseline, and its high FLAIR recall cannot
establish that it detects lesions. All three models had zero MS T1 recall.
ClinFusion had two unparseable CT outputs; the original scoring rules count
them as wrong. No technical execution errors were recorded in these three runs.

The [aggregate CSV](matched_results.csv) was computed from private saved
predictions using `evaluation/stats.py` at upstream `6799e87`. The extension
independently staged the documented scans and scoring metadata; it did not
verify scan hashes against the private original staging copy. The secondary
MOLAB origin metadata was reconstructed from the official clinical table and
is not scored in this summary.

**Figure integration:** Add the completed models as post-freeze extensions
using [the combined figure command](PILOT_RESULTS.md#matched-second-round)
with the original private results and the corresponding extension result
directories. Keep them out of the original preregistered pairwise tests.
Use [`matched_results.csv`](matched_results.csv) for the balanced-accuracy
figure or summary table, and [`matched_answers.csv`](matched_answers.csv)
for the answer-distribution figure. The combined figure command reruns the
shared scorer from private predictions; the aggregate CSVs allow the same
counts to be added to an existing figure workflow without those files.
No pending runs or earlier pilot outputs are included.

| Still queued at the check | Slurm job |
|---|---:|
| RadSight-4B | 4224 |
| NV-Reason-CT | 4225 |
| SGMRI-Qwen8B | 4226 |
