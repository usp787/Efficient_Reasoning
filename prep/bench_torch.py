"""Exact JOINT scorers for Qwen2.5. All deletion indices refer to the current reasoning.

The caller supplies every single-deletion candidate in ascending order. Keep the
post-reasoning tokens (answer and turn ending) in the loss, but never the prompt.
"""
import torch
from transformers import DynamicCache


def target_logprobs(model, hidden, targets, chunk=1024):
    """Bound the vocabulary projection's memory. Keep all token scores on device."""
    if hidden.shape[:2] != targets.shape:
        raise ValueError("causal alignment mismatch")
    flat = hidden.reshape(-1, hidden.shape[-1])
    labels = targets.reshape(-1, 1)
    pieces = []
    for start in range(0, len(flat), chunk):
        logits = model.lm_head(flat[start:start + chunk])
        lp = torch.log_softmax(logits, dim=-1, dtype=torch.float32)
        pieces.append(lp.gather(1, labels[start:start + chunk]))
    return torch.cat(pieces).view_as(targets)


def prefix_cache(cache, length, batch):
    """Fresh DynamicCache per tile. Never append to the original sequence's cache."""
    def view(t):
        return t[:, :, :length, :].expand(batch, -1, -1, -1)

    return DynamicCache(ddp_cache_data=[(view(layer.keys), view(layer.values)) for layer in cache.layers])


@torch.inference_mode()
def score(model, state, seqs, *, shared, tile=32):
    """With shared=True, candidates b..b+tile-1 all keep reasoning[:b]."""
    pre, reason, post = (state[k] for k in ("pre", "reason", "post"))
    p, n = len(pre), len(reason)
    if not p or not post or len(seqs) != n or n == 0 or tile <= 0:
        raise ValueError("expected a nonempty prompt, target and complete ordered deletion set")
    ids = torch.tensor(seqs, dtype=torch.long, device=model.device)
    if ids.shape != (n, p + n - 1 + len(post)):
        raise ValueError("unexpected deletion candidate shape")

    if shared:
        # Prefill only as far as the last tile's shared prefix. Its final input
        # predicts the first token that can differ; recompute that input per row.
        last = ((n - 1) // tile) * tile
        prefix = torch.tensor([pre + reason[:last]], device=model.device)
        base = model.model(input_ids=prefix, use_cache=True)
        lp = target_logprobs(model, base.last_hidden_state[:, p - 1:-1], prefix[:, p:]) if last else None
        cumulative = torch.zeros(last + 1, dtype=torch.float64, device=model.device)
        if last:
            cumulative[1:] = lp[0].double().cumsum(0)

    totals = []
    for b in range(0, n, tile):
        rows = ids[b:b + tile]
        start = p + b - 1 if shared else 0
        cache = prefix_cache(base.past_key_values, start, len(rows)) if shared and start else None
        out = model.model(input_ids=rows[:, start:-1], past_key_values=cache, use_cache=cache is not None)
        first = p + b if shared else p
        hidden = out.last_hidden_state[:, first - start - 1:]
        lp = target_logprobs(model, hidden, rows[:, first:])
        summed = lp.double().sum(1)
        totals.append(summed + cumulative[b] if shared else summed)
        del out, cache
    return torch.cat(totals).tolist()


@torch.inference_mode()
def reference(model, state, seqs):
    """Independent full-sequence forward, as in prune_parity_hf.py, for new long cases."""
    target = len(state["reason"]) - 1 + len(state["post"])
    totals = []
    for i in range(0, len(seqs), 16):
        ids = torch.tensor(seqs[i:i + 16], device=model.device)
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=target + 1).logits[:, :-1]
        lp = torch.log_softmax(logits.float(), -1).gather(2, ids[:, -target:, None])
        totals.extend(lp.double().sum((1, 2)).tolist())
        del logits, lp
    return totals
