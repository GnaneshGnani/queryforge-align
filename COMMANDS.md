# QueryForge-Align Commands

Run from `/fs/nexus-scratch/gnanesh/queryforge-align`.

```bash
cd /fs/nexus-scratch/gnanesh/queryforge-align
source /fs/nexus-scratch/gnanesh/script.sh
export HF_HOME=/fs/nexus-scratch/gnanesh/.cache/huggingface
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=offline
export WANDB_PROJECT=queryforge-align
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ulimit -n 65535 || true
```

## Data

```bash
python3 -u src/data/spider.py \
  --config configs/data_spider.yaml
```

## Base Evaluation

```bash
python3 -u src/eval/run_eval.py \
  --config configs/eval_base.yaml \
  --output-dir artifacts/runs/base_spider_eval \
  --max-rows 200
```

## SFT

Use a 4 GPU allocation:

```bash
srun --account nexus \
  --partition tron \
  --qos high \
  --mem 160G \
  --gres gpu:rtxa6000:4 \
  --cpus-per-task 16 \
  --time 12:00:00 \
  bash -lc '
    cd /fs/nexus-scratch/gnanesh/queryforge-align &&
    source /fs/nexus-scratch/gnanesh/script.sh &&
    export HF_HOME=/fs/nexus-scratch/gnanesh/.cache/huggingface &&
    export TOKENIZERS_PARALLELISM=false &&
    export WANDB_MODE=offline &&
    export WANDB_PROJECT=queryforge-align &&
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True &&
    ulimit -n 65535 || true &&
    python3 -u src/training/sft_trainer.py --config configs/sft_qwen25_coder_7b.yaml
  '
```

Evaluate SFT:

```bash
python3 -u src/eval/run_eval.py \
  --config configs/eval_base.yaml \
  --adapter-path artifacts/runs/sft_spider/adapter \
  --output-dir artifacts/runs/sft_spider_eval
```

## Preference Data

Generate candidates from the SFT adapter:

```bash
python3 -u src/eval/generate_candidates.py \
  --config configs/generate_candidates.yaml
```

Build preference pairs:

```bash
python3 -u src/data/preferences.py \
  --config configs/preferences_spider.yaml
```

## SimPO

```bash
srun --account scavenger \
  --partition scavenger \
  --qos scavenger \
  --mem 160G \
  --gres gpu:rtxa6000:4 \
  --cpus-per-task 16 \
  --time 12:00:00 \
  bash -lc '
    cd /fs/nexus-scratch/gnanesh/queryforge-align &&
    source /fs/nexus-scratch/gnanesh/script.sh &&
    export HF_HOME=/fs/nexus-scratch/gnanesh/.cache/huggingface &&
    export TOKENIZERS_PARALLELISM=false &&
    export WANDB_MODE=offline &&
    export WANDB_PROJECT=queryforge-align &&
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True &&
    ulimit -n 65535 || true &&
    python3 -u src/alignment/trainer.py --config configs/train_simpo_spider.yaml
  '
```

Evaluate SimPO:

```bash
python3 -u src/eval/run_eval.py \
  --config configs/eval_base.yaml \
  --adapter-path artifacts/runs/simpo_spider/adapter \
  --output-dir artifacts/runs/simpo_spider_eval
```

## DPO

DPO loads both policy and reference models. Do not run it from the current
preference data until `reports/spider_full/preference_audit.md` and
`reports/spider_full/manual_review.md` are addressed. The completed SIMPO run
already shows the current preference setup can collapse SQL output validity.

```bash
python3 -u src/alignment/trainer.py \
  --config configs/train_dpo_spider.yaml
```

## Reports

```bash
python3 -u src/reporting/reports.py \
  --run artifacts/runs/base_spider_eval \
  --run artifacts/runs/sft_spider_eval \
  --run artifacts/runs/simpo_spider_eval \
  --output-dir reports/spider
```
