import argparse
import json
from pathlib import Path
import sys

import torch
from tqdm import tqdm


SRC_DIR = next(parent for parent in Path(__file__).resolve().parents if parent.name == "src")
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from config import append_jsonl, load_config, project_path, read_jsonl, save_json
from data.prompts import build_messages
from eval.execution import score_candidate
from eval.normalize import extract_sql
from models.coder import load_base_with_optional_adapter, model_device


def generate_one(model, tokenizer, row, config):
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
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens = config.get("max_new_tokens", 256),
            do_sample = True,
            temperature = config.get("temperature", 0.7),
            top_p = config.get("top_p", 0.95),
            pad_token_id = tokenizer.pad_token_id,
            eos_token_id = tokenizer.eos_token_id,
        )
    new_tokens = output[:, inputs["input_ids"].shape[1]:]
    text = tokenizer.batch_decode(new_tokens, skip_special_tokens = True)[0]
    return extract_sql(text), text


def build_candidate(row, sql, raw_text, source, timeout_ops):
    score, comparison = score_candidate(row, sql, timeout_ops = timeout_ops)
    return {
        "sql": sql,
        "raw_text": raw_text,
        "source": source,
        "score": score,
        "correct": comparison["correct"],
        "predicted_ok": comparison["predicted_ok"],
        "predicted_error": comparison["predicted_error"],
    }


def generate_candidates(config):
    output_path = project_path(config.get("output_path", "data/preferences/spider_candidates.jsonl"))
    completed_ids = set()
    if output_path.exists():
        completed_rows = read_jsonl(output_path)
        completed_ids = {row["id"] for row in completed_rows}
        print("Resuming candidate generation with %d completed rows" % len(completed_ids))
    model, tokenizer = load_base_with_optional_adapter(
        config,
        adapter_path = project_path(config["adapter_path"]) if config.get("adapter_path") else None,
        is_trainable = False,
    )
    model.eval()
    rows = read_jsonl(project_path(config["manifest_path"]), max_rows = config.get("max_rows"))
    timeout_ops = config.get("execution_timeout_ops", 1000000)
    written = len(completed_ids)
    pending_rows = [row for row in rows if row["id"] not in completed_ids]
    progress = tqdm(
        pending_rows,
        desc = "Generating SQL candidates",
        initial = len(completed_ids),
        total = len(rows),
        unit = "row",
    )
    for row in progress:
        candidates = [
            build_candidate(row, row["sql"], row["sql"], "gold", timeout_ops),
        ]
        seen = {row["sql"].strip()}
        for index in range(config.get("num_candidates", 4)):
            sql, raw_text = generate_one(model, tokenizer, row, config)
            if sql.strip() in seen:
                continue
            seen.add(sql.strip())
            candidates.append(build_candidate(row, sql, raw_text, "sample_%d" % index, timeout_ops))
        payload = {
            "id": row["id"],
            "db_id": row["db_id"],
            "db_path": row["db_path"],
            "question": row["question"],
            "schema_text": row["schema_text"],
            "gold_sql": row["sql"],
            "candidates": candidates,
        }
        append_jsonl(payload, output_path)
        written += 1
    report = {
        "rows": written,
        "output_path": str(output_path),
    }
    save_json(report, project_path("artifacts/candidate_generation_report.json"))
    return report


def build_arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default = "configs/generate_candidates.yaml")
    parser.add_argument("--override", action = "append", default = [])
    return parser


def main():
    args = build_arg_parser().parse_args()
    config = load_config(args.config, args.override)
    result = generate_candidates(config)
    print(json.dumps(result, indent = 2, sort_keys = True))


if __name__ == "__main__":
    main()
