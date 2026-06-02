import argparse
import json
import time
from itertools import cycle
from pathlib import Path
import sys

import torch
from peft import PeftModel
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm


SRC_DIR = next(parent for parent in Path(__file__).resolve().parents if parent.name == "src")
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from alignment.dpo_loss import dpo_loss, dpo_margin
from alignment.logprobs import sequence_logprob
from alignment.simpo_loss import simpo_loss, simpo_margin
from config import append_jsonl, load_config, project_path, save_json, save_yaml
from data.prompts import build_messages
from models.coder import load_model_and_tokenizer, model_device
from models.lora import apply_lora
from training.collator import JsonlDataset, move_to_device, pad_sequences


torch.multiprocessing.set_sharing_strategy("file_system")


class PreferenceCollator:
    def __init__(self, tokenizer, max_length = 4096):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def encode_answer(self, row, answer):
        training_row = {
            "db_id": row["db_id"],
            "question": row["question"],
            "schema_text": row["schema_text"],
        }
        prompt_text = self.tokenizer.apply_chat_template(
            build_messages(training_row),
            tokenize = False,
            add_generation_prompt = True,
        )
        full_text = self.tokenizer.apply_chat_template(
            build_messages(training_row, answer = answer),
            tokenize = False,
            add_generation_prompt = False,
        )
        if self.tokenizer.eos_token is not None:
            full_text += self.tokenizer.eos_token
        prompt_ids = self.tokenizer(prompt_text, add_special_tokens = False).input_ids
        full_ids = self.tokenizer(full_text, add_special_tokens = False).input_ids
        full_ids = full_ids[:self.max_length]
        labels = list(full_ids)
        prompt_length = min(len(prompt_ids), len(labels))
        labels[:prompt_length] = [-100] * prompt_length
        return full_ids, labels

    def build_batch(self, rows, key):
        input_ids = []
        labels = []
        for row in rows:
            row_input_ids, row_labels = self.encode_answer(row, row[key])
            input_ids.append(row_input_ids)
            labels.append(row_labels)
        padded_input_ids = pad_sequences(input_ids, self.tokenizer.pad_token_id)
        padded_labels = pad_sequences(labels, -100)
        attention_mask = (padded_input_ids != self.tokenizer.pad_token_id).long()
        return {
            "input_ids": padded_input_ids,
            "attention_mask": attention_mask,
            "labels": padded_labels,
        }

    def __call__(self, rows):
        return {
            "chosen": self.build_batch(rows, "chosen"),
            "rejected": self.build_batch(rows, "rejected"),
        }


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


def latest_alignment_checkpoint(run_dir):
    checkpoint_root = Path(run_dir) / "checkpoints"
    checkpoints = sorted(checkpoint_root.glob("step_*"), key = lambda path: int(path.name.split("_")[-1]) if path.name.split("_")[-1].isdigit() else -1)
    for checkpoint in reversed(checkpoints):
        if (checkpoint / "state.pt").exists() and (checkpoint / "adapter").exists():
            return checkpoint
    return None


def save_adapter(policy, tokenizer, path):
    path = Path(path)
    path.mkdir(parents = True, exist_ok = True)
    policy.save_pretrained(str(path))
    tokenizer.save_pretrained(str(path.parent / "tokenizer"))


def save_alignment_checkpoint(policy, tokenizer, optimizer, checkpoint_dir, step, last_metrics):
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents = True, exist_ok = True)
    save_adapter(policy, tokenizer, checkpoint_dir / "adapter")
    torch.save(
        {
            "step": step,
            "optimizer_state": optimizer.state_dict(),
            "last_metrics": last_metrics,
        },
        checkpoint_dir / "state.pt",
    )


def load_policy(config, resume_from_checkpoint = None):
    policy, tokenizer = load_model_and_tokenizer(
        config,
        device_map = config.get("policy_device_map") or config.get("device_map"),
        max_memory = config.get("policy_max_memory") or config.get("max_memory"),
    )
    if resume_from_checkpoint is not None:
        policy = PeftModel.from_pretrained(policy, str(resume_from_checkpoint / "adapter"), is_trainable = True)
    elif config.get("base_adapter_path"):
        policy = PeftModel.from_pretrained(policy, str(project_path(config["base_adapter_path"])), is_trainable = True)
    else:
        policy = apply_lora(policy, config.get("lora", {}))
    return policy, tokenizer


def load_reference(config):
    reference, _ = load_model_and_tokenizer(
        config,
        device_map = config.get("reference_device_map") or config.get("device_map"),
        max_memory = config.get("reference_max_memory") or config.get("max_memory"),
    )
    if config.get("base_adapter_path"):
        reference = PeftModel.from_pretrained(reference, str(project_path(config["base_adapter_path"])), is_trainable = False)
    reference.eval()
    for parameter in reference.parameters():
        parameter.requires_grad_(False)
    return reference


def train_step(policy, reference_model, batch, objective, config, reference_batch = None):
    policy_chosen_logps, chosen_lengths = sequence_logprob(policy, batch["chosen"])
    policy_rejected_logps, rejected_lengths = sequence_logprob(policy, batch["rejected"])
    if objective == "dpo":
        if reference_batch is None:
            reference_batch = batch
        with torch.no_grad():
            ref_chosen_logps, _ = sequence_logprob(reference_model, reference_batch["chosen"])
            ref_rejected_logps, _ = sequence_logprob(reference_model, reference_batch["rejected"])
        loss = dpo_loss(
            policy_chosen_logps,
            policy_rejected_logps,
            ref_chosen_logps,
            ref_rejected_logps,
            beta = config.get("beta", 0.1),
        )
        margin = dpo_margin(
            policy_chosen_logps,
            policy_rejected_logps,
            ref_chosen_logps,
            ref_rejected_logps,
        )
    else:
        loss = simpo_loss(
            policy_chosen_logps,
            policy_rejected_logps,
            chosen_lengths,
            rejected_lengths,
            beta = config.get("beta", 2.0),
            gamma = config.get("gamma", 1.0),
        )
        margin = simpo_margin(
            policy_chosen_logps,
            policy_rejected_logps,
            chosen_lengths,
            rejected_lengths,
            gamma = config.get("gamma", 1.0),
        )
    return loss, margin


def train_alignment(config, resume_from_checkpoint = None, auto_resume = True):
    objective = config.get("objective", "simpo")
    run_dir = project_path(config.get("run_dir", "artifacts/runs/%s_spider" % objective))
    run_dir.mkdir(parents = True, exist_ok = True)
    save_yaml(config, run_dir / "run_config.yaml")
    if resume_from_checkpoint is None and auto_resume:
        latest_checkpoint = latest_alignment_checkpoint(run_dir)
        if latest_checkpoint is not None:
            resume_from_checkpoint = latest_checkpoint
    if resume_from_checkpoint is not None:
        resume_from_checkpoint = project_path(resume_from_checkpoint)
        print("Resuming %s training from %s" % (objective, resume_from_checkpoint))
    policy, tokenizer = load_policy(config, resume_from_checkpoint = resume_from_checkpoint)
    policy.print_trainable_parameters()
    reference_model = load_reference(config) if objective == "dpo" else None
    train_dataset = JsonlDataset(project_path(config["train_preferences"]), max_rows = config.get("max_train_rows"))
    collator = PreferenceCollator(tokenizer, max_length = config.get("max_length", 4096))
    dataloader = DataLoader(
        train_dataset,
        batch_size = config.get("per_device_train_batch_size", 1),
        shuffle = True,
        collate_fn = collator,
        num_workers = config.get("num_workers", 0),
    )
    optimizer = AdamW(
        [parameter for parameter in policy.parameters() if parameter.requires_grad],
        lr = config.get("learning_rate", 0.00001),
        weight_decay = config.get("weight_decay", 0.0),
    )
    start_step = 0
    last_metrics = {}
    if resume_from_checkpoint is not None:
        resume_state = torch.load(resume_from_checkpoint / "state.pt", map_location = "cpu")
        optimizer.load_state_dict(resume_state["optimizer_state"])
        start_step = int(resume_state.get("step", 0))
        last_metrics = resume_state.get("last_metrics", {})
    gradient_accumulation_steps = config.get("gradient_accumulation_steps", 16)
    max_steps = config.get("max_steps", 800)
    logging_steps = config.get("logging_steps", 10)
    save_steps = config.get("save_steps", 100)
    metrics_path = run_dir / "train_metrics.jsonl"
    if start_step == 0 and metrics_path.exists():
        metrics_path.unlink()
    policy.train()
    start = time.perf_counter()
    progress = tqdm(
        range(start_step, max_steps),
        total = max_steps,
        initial = start_step,
        desc = "Training %s" % objective,
        unit = "step",
    )
    batches = cycle(dataloader)
    optimizer.zero_grad(set_to_none = True)
    for step in progress:
        accumulated_loss = 0.0
        accumulated_margin = 0.0
        for _ in range(gradient_accumulation_steps):
            raw_batch = next(batches)
            batch = move_to_device(raw_batch, model_device(policy))
            reference_batch = None
            if reference_model is not None and model_device(reference_model) != model_device(policy):
                reference_batch = move_to_device(raw_batch, model_device(reference_model))
            loss, margin = train_step(policy, reference_model, batch, objective, config, reference_batch = reference_batch)
            scaled_loss = loss / gradient_accumulation_steps
            scaled_loss.backward()
            accumulated_loss += float(loss.detach().cpu())
            accumulated_margin += float(margin.mean().detach().cpu())
        optimizer.step()
        optimizer.zero_grad(set_to_none = True)
        train_loss = accumulated_loss / gradient_accumulation_steps
        train_margin = accumulated_margin / gradient_accumulation_steps
        last_metrics = {
            "step": step + 1,
            "loss": train_loss,
            "margin": train_margin,
            "objective": objective,
        }
        progress.set_postfix(loss = "%.4f" % train_loss, margin = "%.4f" % train_margin)
        if (step + 1) % logging_steps == 0 or step == 0:
            append_jsonl(last_metrics, metrics_path)
        if (step + 1) % save_steps == 0:
            save_alignment_checkpoint(
                policy,
                tokenizer,
                optimizer,
                run_dir / "checkpoints" / ("step_%06d" % (step + 1)),
                step + 1,
                last_metrics,
            )
    adapter_dir = run_dir / "adapter"
    save_adapter(policy, tokenizer, adapter_dir)
    save_alignment_checkpoint(
        policy,
        tokenizer,
        optimizer,
        run_dir / "checkpoints" / ("step_%06d" % max_steps),
        max_steps,
        last_metrics,
    )
    seconds = time.perf_counter() - start
    summary = {
        "objective": objective,
        "run_dir": str(run_dir),
        "adapter_dir": str(adapter_dir),
        "train_rows": len(train_dataset),
        "max_steps": max_steps,
        "wall_clock_seconds": seconds,
        "last_metrics": last_metrics,
    }
    save_json(summary, run_dir / ("%s_run_summary.json" % objective))
    save_json(gpu_memory_report(), run_dir / "gpu_memory.json")
    return summary


def build_arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default = "configs/train_simpo_spider.yaml")
    parser.add_argument("--resume", default = None)
    parser.add_argument("--no-auto-resume", action = "store_true")
    parser.add_argument("--override", action = "append", default = [])
    return parser


def main():
    args = build_arg_parser().parse_args()
    config = load_config(args.config, args.override)
    result = train_alignment(
        config,
        resume_from_checkpoint = args.resume,
        auto_resume = not args.no_auto_resume,
    )
    print(json.dumps(result, indent = 2, sort_keys = True))


if __name__ == "__main__":
    main()

