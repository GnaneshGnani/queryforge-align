# QueryForge-Align

Text-to-SQL fine-tuning and executable-feedback post-training on Spider.

## What Is Implemented

- Spider materialization with SQLite execution.
- Base model evaluation.
- Qwen2.5-Coder LoRA SFT.
- Candidate SQL generation.
- Executable preference construction from query results.
- SIMPO post-training ablation.
- Full 1034-row validation comparison for base, SFT, and SIMPO.
- Bootstrap confidence intervals, paired deltas, SQL bucket analysis, and SIMPO failure analysis.

## Full Spider Validation Results

| run | execution accuracy | valid SQL | exact SQL |
| --- | --- | --- | --- |
| base | 75.24% | 95.45% | 8.90% |
| SFT | 76.21% | 95.74% | 21.37% |
| SIMPO | 4.64% | 8.41% | 0.48% |

SFT is the best usable checkpoint. SIMPO is a completed negative ablation: it collapsed SQL validity.

## Reports

- Full comparison: `reports/spider_full/alignment_report.md`
- Rigor report: `reports/spider_full/rigor_report.md`
- Error analysis: `reports/spider_full/error_analysis.md`
- Preference audit: `reports/spider_full/preference_audit.md`
- Qualitative examples: `reports/spider_full/qualitative_examples.jsonl`
- Manual review: `reports/spider_full/manual_review.md`
- Earlier report: `reports/spider/alignment_report.md`
- Dataset notes: `DATASETS.md`

## Run Environment

```bash
source /fs/nexus-scratch/gnanesh/script.sh
cd /fs/nexus-scratch/gnanesh/queryforge-align
export PYTHONPATH=/fs/nexus-scratch/gnanesh/queryforge-align
export WANDB_MODE=offline
```

## Key Runners

```bash
bash /fs/nexus-scratch/gnanesh/run_logs/queryforge/run_queryforge_gamma_a5000.sh
bash run_queryforge_base_full_gamma_a5000.sh
```

For commands and resumable markers, see `COMMANDS.md` and `/fs/nexus-scratch/gnanesh/run_logs/queryforge*`.

Do not run another DPO/SIMPO pass until the preference audit and manual review
are addressed. The current SIMPO result is intentionally retained as a negative
post-training ablation.
