"""Chat formatting for the Qwen teacher and the Mistral student, with the boundary checks to run before training.

Mistral-7B-Instruct-v0.3's template inserts the system message only when the user turn is the last message
(`loop.last and system_message is defined`). Once the assistant turn is appended, the instruction silently
disappears, so the training text no longer starts with the inference prompt and prompt-length masking cuts into
the target. For Mistral we therefore fold the instruction into the user turn, which reproduces the template's own
inference prompt exactly ("[INST] " + system + "\n\n" + question + "[/INST]").
"""

# Appendix B.2 / authors' code/sample_teacher.py (commit 6c7e75a, line 209).
GSM8K_SYSTEM = '''You are a helpful assistant. Please solve the following problem step by step. At the end, output the final **answer only in the JSON format**:\n\n{"answer": "[numeric answer only]"}'''

FAMILIES = ("qwen", "mistral")


def build_messages(family, system, question, response=None):
    """Messages for one example; response=None gives the inference prompt."""
    if family not in FAMILIES:
        raise ValueError(family)
    if family == "mistral":
        msgs = [{"role": "user", "content": system + "\n\n" + question}]
    else:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    if response is not None:
        msgs.append({"role": "assistant", "content": response})
    return msgs


def reference_prompt(tok, system, question):
    """The prompt the template itself renders for a system + user conversation (what inference must match)."""
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def boundary_problems(tok, family, system, question, target, messages_fn=build_messages):
    """Return a list of problems (empty if fine) for one (question, target) pair.

    Checks: (1) the prompt equals the template's own system+user inference prompt; (2) the full training text
    starts with that prompt, as text and as token IDs; (3) the tokens after the prompt are non-empty and decode
    to the target, so prompt-length masking supervises exactly the target (plus end-of-turn tokens).
    """
    problems = []
    prompt = tok.apply_chat_template(messages_fn(family, system, question), tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(messages_fn(family, system, question, target), tokenize=False)
    if prompt != reference_prompt(tok, system, question):
        problems.append("prompt differs from the template's system+user inference prompt")
    if not full.startswith(prompt):
        problems.append("training text does not start with the inference prompt")
    p_ids = tok.encode(prompt, add_special_tokens=False)
    f_ids = tok.encode(full, add_special_tokens=False)
    if f_ids[:len(p_ids)] != p_ids:
        problems.append("token IDs of the prompt are not a prefix of the training token IDs")
    supervised = f_ids[len(p_ids):]
    if not supervised:
        problems.append("zero supervised tokens after the prompt")
    elif tok.decode(supervised, skip_special_tokens=True).strip() != target.strip():
        problems.append("supervised tokens do not decode to the target")
    return problems
