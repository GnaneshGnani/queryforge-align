import inspect

from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


DEFAULT_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def build_lora_config(config):
    return LoraConfig(
        r = config.get("r", 16),
        lora_alpha = config.get("lora_alpha", 32),
        lora_dropout = config.get("lora_dropout", 0.05),
        bias = config.get("bias", "none"),
        task_type = "CAUSAL_LM",
        target_modules = config.get("target_modules", DEFAULT_TARGET_MODULES),
    )


def apply_lora(model, config):
    kwargs = {}
    signature = inspect.signature(prepare_model_for_kbit_training)
    if "gradient_checkpointing_kwargs" in signature.parameters:
        kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    model = prepare_model_for_kbit_training(model, **kwargs)
    return get_peft_model(model, build_lora_config(config))

