import torch.nn.functional as F


def simpo_loss(chosen_logps, rejected_logps, chosen_lengths, rejected_lengths, beta = 2.0, gamma = 1.0):
    chosen_avg = chosen_logps / chosen_lengths.clamp_min(1)
    rejected_avg = rejected_logps / rejected_lengths.clamp_min(1)
    logits = beta * (chosen_avg - rejected_avg - gamma)
    return -F.logsigmoid(logits).mean()


def simpo_margin(chosen_logps, rejected_logps, chosen_lengths, rejected_lengths, gamma = 1.0):
    chosen_avg = chosen_logps / chosen_lengths.clamp_min(1)
    rejected_avg = rejected_logps / rejected_lengths.clamp_min(1)
    return chosen_avg - rejected_avg - gamma

