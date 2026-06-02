import torch
import torch.nn.functional as F


def sequence_logprob(model, batch):
    outputs = model(
        input_ids = batch["input_ids"],
        attention_mask = batch["attention_mask"],
    )
    logits = outputs.logits[:, :-1, :]
    labels = batch["labels"][:, 1:]
    mask = labels.ne(-100)
    safe_labels = labels.masked_fill(~mask, 0)
    log_probs = F.log_softmax(logits, dim = -1)
    token_log_probs = torch.gather(log_probs, dim = -1, index = safe_labels.unsqueeze(-1)).squeeze(-1)
    token_log_probs = token_log_probs * mask
    lengths = mask.sum(dim = -1)
    return token_log_probs.sum(dim = -1), lengths

