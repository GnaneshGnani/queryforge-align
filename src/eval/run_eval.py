import argparse
import json
from pathlib import Path
import sys
import time

import torch
from tqdm import tqdm


SRC_DIR = next(parent for parent in Path(__file__).resolve().parents if parent.name == "src")
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from config import append_jsonl, load_config, project_path, read_jsonl, save_json
from data.prompts import build_messages
from eval.execution import compare_sql
from eval.normalize import extract_sql, normalize_sql
from models.coder import load_base_with_optional_adapter, model_device


def generate_sql(model, tokenizer, row, config):
    messages = build_messages(row)
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize = False,
        add_generation_prompt = True,
    )
    inputs = tokenizer(
        prompt,
        return_tensors = "pt",
        truncation = True,
        max_length = config.get("max_length", 4096),
    ).to(model_device(model))
    temperature = float(config.get("temperature", 0.0))
    start = time.perf_counter()
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens = config.get("max_new_tokens", 256),
            do_sample = temperature > 0.0,
            temperature = max(temperature, 0.0001),
            top_p = config.get("top_p", 1.0),
            pad_token_id = tokenizer.pad_token_id,
            eos_token_id = tokenizer.eos_token_id,
        )
    latency = time.perf_counter() - start
    new_tokens = output[:, inputs["input_ids"].shape[1]:]
    text = tokenizer.batch_decode(new_tokens, skip_special_tokens = True)[0]
    return extract_sql(text), text, latency


def aggregate_metrics(rows):
    total = len(rows)
    if total == 0:
        return {}
    correct = sum(1 for row in rows if row["correct"])
    valid = sum(1 for row in rows if row["predicted_ok"])
    exact_sql = sum(1 for row in rows if normalize_sql(row["prediction"]) == normalize_sql(row["sql"]))
    latencies = sorted(row["latency_seconds"] for row in rows)
    return {
        "rows": total,
        "execution_accuracy": correct / total,
        "valid_sql_rate": valid / total,
        "exact_sql_rate": exact_sql / total,
        "latency": {
            "mean": sum(latencies) / total,
            "p50": latencies[int(total * 0.50)],
            "p95": latencies[min(total - 1, int(total * 0.95))],
        },
    }


def row_key(row):
    return str(row.get("id", ""))


def load_completed_predictions(path, wanted_keys):
    if not path.exists():
        return {}
    completed = {}
    for row in read_jsonl(path):
        key = row_key(row)
        if key in wanted_keys:
            completed[key] = row
    return completed


def evaluate(config, adapter_path = None, output_dir = None, max_rows = None):
    output_dir = project_path(output_dir or "artifacts/runs/eval")
    output_dir.mkdir(parents = True, exist_ok = True)
    predictions_path = output_dir / "predictions.jsonl"
    model, tokenizer = load_base_with_optional_adapter(
        config,
        adapter_path = project_path(adapter_path) if adapter_path is not None else None,
        is_trainable = False,
    )
    model.eval()
    rows = read_jsonl(project_path(config["manifest_path"]), max_rows = max_rows)
    keys = [row_key(row) for row in rows]
    wanted_keys = set(keys)
    predictions_by_key = load_completed_predictions(predictions_path, wanted_keys)
    with tqdm(total = len(rows), initial = len(predictions_by_key), desc = "Evaluating SQL", unit = "row") as progress:
        for row, key in zip(rows, keys):
            if key in predictions_by_key:
                continue
            prediction, raw_text, latency = generate_sql(model, tokenizer, row, config)
            comparison = compare_sql(
                row["db_path"],
                prediction,
                row["sql"],
                timeout_ops = config.get("execution_timeout_ops", 1000000),
            )
            output = {
                "id": row["id"],
                "db_id": row["db_id"],
                "question": row["question"],
                "sql": row["sql"],
                "prediction": prediction,
                "raw_prediction": raw_text,
                "correct": comparison["correct"],
                "predicted_ok": comparison["predicted_ok"],
                "predicted_error": comparison["predicted_error"],
                "predicted_rows": comparison["predicted_rows"],
                "gold_rows": comparison["gold_rows"],
                "latency_seconds": latency,
            }
            predictions_by_key[key] = output
            append_jsonl(output, predictions_path)
            progress.update(1)
    predictions = [predictions_by_key[key] for key in keys if key in predictions_by_key]
    metrics = aggregate_metrics(predictions)
    save_json(metrics, output_dir / "metrics.json")
    save_json(
        {
            "adapter_path": str(adapter_path) if adapter_path is not None else None,
            "output_dir": str(output_dir),
            "metrics": metrics,
        },
        output_dir / "run_summary.json",
    )
    return {
        "output_dir": str(output_dir),
        "metrics": metrics,
    }


def build_arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default = "configs/eval_base.yaml")
    parser.add_argument("--adapter-path", default = None)
    parser.add_argument("--output-dir", default = None)
    parser.add_argument("--max-rows", type = int, default = None)
    parser.add_argument("--override", action = "append", default = [])
    return parser


def main():
    args = build_arg_parser().parse_args()
    config = load_config(args.config, args.override)
    result = evaluate(config, adapter_path = args.adapter_path, output_dir = args.output_dir, max_rows = args.max_rows)
    print(json.dumps(result, indent = 2, sort_keys = True))


if __name__ == "__main__":
    main()
