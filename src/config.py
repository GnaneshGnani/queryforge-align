import copy
import json
from pathlib import Path

import yaml


PROJECT_DIR = Path(__file__).resolve().parent.parent


def project_path(path):
    path = Path(path)
    if path.is_absolute():
        return path
    return PROJECT_DIR / path


def load_raw_config(path):
    path = Path(path)
    text = path.read_text(encoding = "utf-8")
    if path.suffix in {".yaml", ".yml"}:
        return yaml.safe_load(text)
    return json.loads(text)


def load_config(path = None, overrides = None):
    config = {}
    if path is not None:
        config = load_raw_config(path)
    config = copy.deepcopy(config)
    for override in overrides or []:
        apply_override(config, override)
    return config


def apply_override(config, override):
    if "=" not in override:
        raise ValueError("Override must contain one key/value separator: %s" % override)
    dotted_key, raw_value = override.split("=", 1)
    value = parse_value(raw_value)
    target = config
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        target = target.setdefault(part, {})
    target[parts[-1]] = value


def parse_value(raw_value):
    try:
        return json.loads(raw_value)
    except ValueError:
        return raw_value


def read_jsonl(path, max_rows = None):
    rows = []
    path = Path(path)
    with path.open("r", encoding = "utf-8") as handle:
        for index, line in enumerate(handle):
            if max_rows is not None and index >= max_rows:
                break
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(rows, path):
    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    with path.open("w", encoding = "utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii = False) + "\n")


def append_jsonl(row, path):
    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    with path.open("a", encoding = "utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii = False) + "\n")


def save_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_text(json.dumps(value, indent = 2, sort_keys = True), encoding = "utf-8")


def save_yaml(value, path):
    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_text(yaml.safe_dump(value, sort_keys = False), encoding = "utf-8")

