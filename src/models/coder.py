from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"


def torch_dtype(name):
    if name == "float16":
        return torch.float16
    if name == "float32":
        return torch.float32
    return torch.bfloat16


def quantization_config(load_in_4bit = True):
    if not load_in_4bit:
        return None
    return BitsAndBytesConfig(
        load_in_4bit = True,
        bnb_4bit_quant_type = "nf4",
        bnb_4bit_compute_dtype = torch.bfloat16,
        bnb_4bit_use_double_quant = True,
    )


def load_tokenizer(model_id = MODEL_ID):
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code = True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_model(model_id = MODEL_ID, load_in_4bit = True, dtype = "bfloat16", attn_implementation = "sdpa", device_map = "auto", max_memory = None):
    kwargs = {
        "quantization_config": quantization_config(load_in_4bit = load_in_4bit),
        "device_map": device_map,
        "torch_dtype": torch_dtype(dtype),
        "attn_implementation": attn_implementation,
        "trust_remote_code": True,
    }
    if max_memory is not None:
        kwargs["max_memory"] = max_memory
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.config.use_cache = False
    return model


def load_model_and_tokenizer(config, device_map = None, max_memory = None):
    tokenizer = load_tokenizer(config.get("model_id", MODEL_ID))
    model = load_model(
        model_id = config.get("model_id", MODEL_ID),
        load_in_4bit = config.get("load_in_4bit", True),
        dtype = config.get("torch_dtype", "bfloat16"),
        attn_implementation = config.get("attn_implementation", "sdpa"),
        device_map = device_map or config.get("device_map", "auto"),
        max_memory = max_memory or config.get("max_memory"),
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    return model, tokenizer


def load_adapter_model(config, adapter_path):
    model, tokenizer = load_model_and_tokenizer(config)
    model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()
    return model, tokenizer


def load_base_with_optional_adapter(config, adapter_path = None, is_trainable = False, device_map = None, max_memory = None):
    model, tokenizer = load_model_and_tokenizer(config, device_map = device_map, max_memory = max_memory)
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, str(Path(adapter_path)), is_trainable = is_trainable)
    return model, tokenizer


def model_device(model):
    for candidate in [model, getattr(model, "base_model", None), getattr(getattr(model, "base_model", None), "model", None)]:
        device_map = getattr(candidate, "hf_device_map", None)
        if device_map:
            for device in device_map.values():
                if isinstance(device, int):
                    return torch.device("cuda:%d" % device)
                if isinstance(device, str) and device.startswith("cuda"):
                    return torch.device(device)
    if hasattr(model, "device"):
        return model.device
    return next(model.parameters()).device

