# Matched benchmark extension

All six original post-freeze runs are complete and scored as of
**11 December 2026**. Each run contains one record per
patient on IXI T1 (120), MOLAB (75), MS T1 (30), and chest CT (60), plus the
separate MS FLAIR condition (30). Each run also recorded five blank controls.
The full-JSON prompt and target-label scoring are shared with the original
benchmark. The adapters retain their documented model-specific preprocessing.

| Model (job) | Dev validation | Brain balanced accuracy [95% CI] | IXI | MOLAB | MS T1 | MS FLAIR | Chest CT balanced accuracy | Scan parse / execution errors |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ClinFusion-8B (4223) | Passed | 53.72% [49.78, 57.39] | 95.83% | 65.33% | 0.00% | 13.33% | 56.67% | 2 / 0 |
| Hulu-Med7B (4117) | Passed | 33.33% [33.33, 33.33] | 0.00% | 100.00% | 0.00% | 93.33% | 50.00% | 0 / 0 |
| Photon-S1 (4120) | Passed | 26.00% [23.33, 28.61] | 76.67% | 1.33% | 0.00% | 0.00% | 31.67% | 0 / 0 |
| RadSight-4B (4224) | Not validated | 6.67% [2.22, 12.22] | 0.00% | 0.00% | 20.00% | 60.00% | 45.00% | 139 / 0 |
| NV-Reason-CT (4225) | Not validated | 0.00% [0.00, 0.00] | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 313 / 2 |
| SGMRI-Qwen8B (4226) | Not validated | 0.00% [0.00, 0.00] | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 315 / 0 |

The brain score averages recall across the three T1 cohorts. FLAIR is a
separate MS-only condition; chest CT is normal versus abnormal. Hulu's
33.33% is the constant-answer baseline, and its high FLAIR recall cannot
establish that it detects lesions. Parse and execution errors count as wrong
and stay in the denominator. RadSight, NV and SGMRI also failed to parse all
five of their blank controls each; the other controls parsed. RadSight had no
comparable dev real/blank difference. NV and SGMRI also had no usable dev
diagnosis. NV and SGMRI produced no scorable diagnosis on the paper split, so
their zero scores characterize the shared protocol's output failures.

The [aggregate CSV](matched_results.csv) was computed from private saved
predictions using `evaluation/stats.py` at `8685db7`; the first three aggregate
rows reproduce the earlier scorer at `6799e87`. The extension
independently staged the documented scans and scoring metadata; it did not
verify scan hashes against the private original staging copy. The secondary
MOLAB origin metadata was reconstructed from the official clinical table and
is not scored in this summary.

**Figure integration:** Add the six models as descriptive post-freeze extensions
using [the combined figure command](PILOT_RESULTS.md#matched-second-round)
with the original private results and the corresponding extension result
directories. Keep them out of the original preregistered pairwise tests.
Use [`matched_results.csv`](matched_results.csv) for the balanced-accuracy
figure or summary table, and [`matched_answers.csv`](matched_answers.csv)
for the answer-distribution figure. The combined figure command reruns the
shared scorer from private predictions; the aggregate CSVs allow the same
counts to be added to an existing figure workflow without those files.
Earlier pilots and exploratory dev retries are separate from these results.
