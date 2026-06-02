import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from data.prompts import build_messages


class JsonlDataset(Dataset):
    def __init__(self, path, max_rows = None):
        self.path = Path(path)
        self.rows = []
        with self.path.open("r", encoding = "utf-8") as handle:
            for index, line in enumerate(handle):
                if max_rows is not None and index >= max_rows:
                    break
                line = line.strip()
                if line:
                    self.rows.append(json.loads(line))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def pad_sequences(sequences, pad_value):
    max_length = max(len(sequence) for sequence in sequences)
    output = []
    for sequence in sequences:
        output.append(sequence + [pad_value] * (max_length - len(sequence)))
    return torch.tensor(output, dtype = torch.long)


class SQLSFTCollator:
    def __init__(self, tokenizer, max_length = 4096):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def encode_row(self, row):
        prompt_text = self.tokenizer.apply_chat_template(
            build_messages(row),
            tokenize = False,
            add_generation_prompt = True,
        )
        full_text = self.tokenizer.apply_chat_template(
            build_messages(row, answer = row["sql"]),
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

    def __call__(self, rows):
        input_ids = []
        labels = []
        for row in rows:
            row_input_ids, row_labels = self.encode_row(row)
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


def move_to_device(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: move_to_device(item, device) for key, item in value.items()}
    return value

