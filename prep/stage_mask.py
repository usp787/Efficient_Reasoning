"""Project a greedy Qwen deletion mask onto the unshortened Mistral assistant turn."""
import hashlib
import json

from chat_format import build_messages, GSM8K_SYSTEM
from stage_b1 import require
import train_sft


def project(q_offsets, removed, n_chars, offsets, origin, answer):
    """All coordinates are Unicode character offsets. Answer and EOS always win."""
    live = [True] * n_chars
    for j in removed:
        start, end = q_offsets[j]
        live[start:end] = [False] * (end - start)
    cut = origin + n_chars
    positions, split = [], 0
    for j, (start, end) in enumerate(offsets[:answer]):
        lo, hi = max(start, origin), min(end, cut)
        if hi <= lo:
            continue
        kept = sum(live[lo-origin:hi-origin])
        split += 0 < kept < hi - lo
        if 2 * kept >= hi - lo:
            positions.append(j)
    return positions + list(range(answer, len(offsets))), split


def make_mask(ex, full, order, cut, qt, mt, p):
    target = full["target"]
    reason = ex["response_reason"]
    require(target == reason + ex["response_answer"] and full["question"] == ex["question"], "full target drift")
    q = qt(reason, add_special_tokens=False, return_offsets_mapping=True)
    require(q["input_ids"] == ex["reason"], "Qwen rationale IDs changed")
    messages = build_messages("mistral", GSM8K_SYSTEM, full["question"], target)
    text = mt.apply_chat_template(messages, tokenize=False)
    prompt = mt.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    require(text == prompt + " " + target.strip() + mt.eos_token, "unexpected assistant template")
    enc = mt(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"][-full["supervised_tokens"]:]
    offsets = enc["offset_mapping"][-len(ids):]
    origin = len(prompt) + 1 - (len(target) - len(target.lstrip()))
    answer = next(j for j, (_, end) in enumerate(offsets) if end > origin + len(reason))
    positions, split = project(q["offset_mapping"], order[:cut["qwen_deleted"]], len(reason),
                               offsets, origin, answer)
    row = dict(full, condition=f"masked_greedy_{p}", loss_positions=positions, answer_start=answer,
               assistant_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
               mixed_tokens=split, physical_supervised=cut["supervised_tokens"])
    # Validate the actual trainer inputs before releasing either GPU allocation.
    all_ids, labels = train_sft.encode(mt, row)
    require(all_ids == enc["input_ids"] and sum(x != -100 for x in labels) == len(positions), "mask drift")
    return row


def stats(rows):
    total = sum(len(r["loss_positions"]) for r in rows)
    reasoning = sum(r["answer_start"] for r in rows)
    assistant = sum(r["supervised_tokens"] for r in rows)
    answer = assistant - reasoning
    return dict(examples=len(rows), context_retained=1.0, assistant_context_tokens=assistant,
                supervised_tokens_total=total, supervised_reasoning=total-answer,
                fraction_reasoning_supervised=(total-answer)/reasoning,
                answer_including_eos=answer, answer_loss_share=answer/total,
                physical_supervised=sum(r["physical_supervised"] for r in rows),
                mixed_tokens=sum(r["mixed_tokens"] for r in rows),
                straddles=sum(r["straddle"] for r in rows),
                weights="1 per selected token, answer and EOS, 0 elsewhere. Mean over active labels per update.")
