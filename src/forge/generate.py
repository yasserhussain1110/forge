import torch
from forge.model import Llama
from math import inf

def generate(model: Llama, input_tokens, eos_tokens, max_tokens, temperature=0, top_k=0, top_p=1, on_token=None):
    max_new_tokens = model.max_sequence_length - len(input_tokens)
    max_new_tokens = min(max_new_tokens, max_tokens)
    if max_new_tokens <= 0:
        raise ValueError("prompt too long: N tokens, limit M")
    start = 0
    model.reset_kv_cache()
    finish_reason = "length"
    for _ in range(max_new_tokens):
        response = sample(model(input_tokens[start:,])[-1], temperature, top_k, top_p)
        start = input_tokens.size()[0]
        if response in eos_tokens:
            finish_reason = "stop"
            break
        if on_token is not None:
            on_token(response)
        input_tokens = torch.cat((input_tokens, response[None,...]), dim=0)
    return input_tokens, len(input_tokens), finish_reason

def generate_stream(model: Llama, input_tokens, eos_tokens, max_tokens, temperature=0, top_k=0, top_p=1, on_token=None):
    max_new_tokens = model.max_sequence_length - len(input_tokens)
    max_new_tokens = min(max_new_tokens, max_tokens)
    if max_new_tokens <= 0:
        raise ValueError("prompt too long: N tokens, limit M")
    start = 0
    model.reset_kv_cache()
    for _ in range(max_new_tokens):
        response = sample(model(input_tokens[start:,])[-1], temperature, top_k, top_p)
        start = input_tokens.size()[0]
        if response in eos_tokens:
            break
        if on_token is not None:
            yield on_token(response)
        input_tokens = torch.cat((input_tokens, response[None,...]), dim=0)

def sample(logits, temperature, top_k, top_p):
    logits = logits.float()
    if temperature == 0:
        return torch.argmax(logits)
    logits = logits / temperature
    top_k = min(top_k, logits.size(-1))
    if top_k > 0:
        kth_val = torch.topk(logits, top_k).values[-1]
        mask = logits < kth_val
        logits[mask] = -inf
    if top_p < 1:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumsum = torch.cumsum(sorted_probs, dim=0)
        cumsum -= sorted_probs
        drop = cumsum >= top_p
        logits[sorted_idx[drop]] = -inf
    probs = torch.softmax(logits, dim=-1)
    token = torch.multinomial(probs, num_samples=1)
    return token[0]
