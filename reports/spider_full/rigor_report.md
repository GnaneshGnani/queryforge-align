# QueryForge Rigor Report

| run | rows | exec acc | exec 95% CI | valid SQL | valid 95% CI | exact SQL |
| --- | --- | --- | --- | --- | --- | --- |
| base | 1034 | 75.24% | 72.73% to 77.66% | 95.45% | 94.20% to 96.62% | 8.90% |
| sft | 1034 | 76.21% | 73.69% to 78.82% | 95.74% | 94.39% to 96.91% | 21.37% |
| simpo | 1034 | 4.64% | 3.29% to 6.00% | 8.41% | 6.67% to 10.06% | 0.48% |

## Paired Deltas

| comparison | rows | delta | 95% CI |
| --- | --- | --- | --- |
| sft_minus_base | 1034 | 0.97% | -1.45% to 3.48% |
| simpo_minus_sft | 1034 | -71.57% | -74.27% to -68.57% |

## SQL Buckets

| bucket | base | sft | simpo |
| --- | --- | --- | --- |
| aggregation | 87.56% | 90.05% | 6.47% |
| filter | 83.65% | 80.50% | 7.55% |
| grouping | 67.50% | 73.33% | 0.00% |
| join | 65.69% | 66.42% | 0.00% |
| ordering | 80.81% | 83.84% | 11.11% |
| simple | 85.11% | 78.72% | 25.53% |

## SIMPO Collapse

- SIMPO collapsed mainly by breaking SQL format and validity, not by producing plausible-but-wrong SQL.
- The valid SQL rate fell from the SFT level to single digits, so this run should be reported as a failed preference-training ablation.
- SFT is the best usable QueryForge checkpoint from the completed runs.
