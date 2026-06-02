import argparse
import inspect
import json
from pathlib import Path
import sys
import time

import torch
from transformers import Trainer, TrainingArguments


SRC_DIR = next(parent for parent in Path(__file__).resolve().parents if parent.name == "src")
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from config import load_config, project_path, save_json, save_yaml
from models.coder import load_model_and_tokenizer
from models.lora import apply_lora
from training.collator import JsonlDataset, SQLSFTCollator


torch.multiprocessing.set_sharing_strategy("file_system")


def latest_trainer_checkpoint(run_dir):
    checkpoint_root = Path(run_dir) / "checkpoints"
    checkpoints = sorted(checkpoint_root.glob("checkpoint-*"), key = lambda path: int(path.name.split("-")[-1]) if path.name.split("-")[-1].isdigit() else -1)
    if checkpoints:
        return checkpoints[-1]
    return None


def gpu_memory_report():
    if not torch.cuda.is_available():
        return {}
    report = {}
    for index in range(torch.cuda.device_count()):
        report["cuda:%d" % index] = {
            "peak_allocated_gb": torch.cuda.max_memory_allocated(index) / (1024 ** 3),
            "peak_reserved_gb": torch.cuda.max_memory_reserved(index) / (1024 ** 3),
        }
    return report


def training_args_from_config(config, run_dir):
    training = config.get("training", {})
    kwargs = {
        "output_dir": str(run_dir / "checkpoints"),
        "per_device_train_batch_size": training.get("per_device_train_batch_size", 1),
        "per_device_eval_batch_size": training.get("per_device_eval_batch_size", 1),
        "gradient_accumulation_steps": training.get("gradient_accumulation_steps", 16),
        "learning_rate": training.get("learning_rate", 0.00002),
        "num_train_epochs": training.get("num_train_epochs", 2),
        "bf16": training.get("bf16", True),
        "logging_steps": training.get("logging_steps", 10),
        "save_steps": training.get("save_steps", 250),
        "eval_steps": training.get("eval_steps", 500),
        "save_strategy": "steps",
        "warmup_steps": training.get("warmup_steps", 0),
        "weight_decay": training.get("weight_decay", 0.0),
        "report_to": training.get("report_to", []),
        "remove_unused_columns": False,
        "dataloader_num_workers": training.get("dataloader_num_workers", 2),
        "gradient_checkpointing": training.get("gradient_checkpointing", True),
    }
    signature = inspect.signature(TrainingArguments.__init__)
    if "eval_strategy" in signature.parameters:
        kwargs["eval_strategy"] = "steps"
    else:
        kwargs["evaluation_strategy"] = "steps"
    return TrainingArguments(**kwargs)


def train_sft(config, resume_from_checkpoint = None, auto_resume = True):
    run_dir = project_path(config.get("run_dir", "artifacts/runs/sft_spider"))
    run_dir.mkdir(parents = True, exist_ok = True)
    save_yaml(config, run_dir / "run_config.yaml")
    model, tokenizer = load_model_and_tokenizer(config)
    model = apply_lora(model, config.get("lora", {}))
    model.print_trainable_parameters()
    train_dataset = JsonlDataset(project_path(config["train_manifest"]), max_rows = config.get("max_train_rows"))
    eval_dataset = JsonlDataset(project_path(config["validation_manifest"]), max_rows = config.get("max_eval_rows"))
    collator = SQLSFTCollator(tokenizer, max_length = config.get("max_length", 4096))
    trainer = Trainer(
        model = model,
        args = training_args_from_config(config, run_dir),
        train_dataset = train_dataset,
        eval_dataset = eval_dataset,
        data_collator = collator,
    )
    if resume_from_checkpoint is None and auto_resume:
        latest_checkpoint = latest_trainer_checkpoint(run_dir)
        if latest_checkpoint is not None:
            resume_from_checkpoint = str(latest_checkpoint)
    if resume_from_checkpoint is not None:
        print("Resuming SFT training from %s" % resume_from_checkpoint)
    start = time.perf_counter()
    result = trainer.train(resume_from_checkpoint = resume_from_checkpoint)
    seconds = time.perf_counter() - start
    adapter_dir = run_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(run_dir / "tokenizer"))
    metrics = dict(result.metrics)
    metrics["wall_clock_seconds"] = seconds
    metrics["train_rows"] = len(train_dataset)
    metrics["eval_rows"] = len(eval_dataset)
    save_json(metrics, run_dir / "train_metrics.json")
    save_json(gpu_memory_report(), run_dir / "gpu_memory.json")
    save_json(
        {
            "run_dir": str(run_dir),
            "adapter_dir": str(adapter_dir),
            "train_rows": len(train_dataset),
            "eval_rows": len(eval_dataset),
            "wall_clock_seconds": seconds,
        },
        run_dir / "run_summary.json",
    )
    return metrics


def build_arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default = "configs/sft_qwen25_coder_7b.yaml")
    parser.add_argument("--resume", default = None)
    parser.add_argument("--no-auto-resume", action = "store_true")
    parser.add_argument("--override", action = "append", default = [])
    return parser


def main():
    args = build_arg_parser().parse_args()
    config = load_config(args.config, args.override)
    metrics = train_sft(config, resume_from_checkpoint = args.resume, auto_resume = not args.no_auto_resume)
    print(json.dumps(metrics, indent = 2, sort_keys = True))


if __name__ == "__main__":
    main()

