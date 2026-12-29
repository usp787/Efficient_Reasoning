"""Optional GSM8K pruning constraint. Apply to the original reasoning only."""
import re

# Keep the printed representation, including internal punctuation. No arithmetic evaluation.
NUMBER = re.compile(r"[0-9]+(?:[.,:][0-9]+)*")
SYMBOL = re.compile(r"[+\-*/=%^×÷−≈{}()]|\.(?=[0-9])")
COMMAND = re.compile(r"\\(?:times|div|cdot|frac|sqrt|approx)(?![A-Za-z])")
FRACTION = re.compile(r"\\frac\{[^{}]*\}\{[^{}]*\}")


def protected_positions(text, offsets, order):
    """Return immutable original token indices. Offsets use Unicode characters.

    For randomized deletion, pass the original permutation so a necessary separator
    survives as late as possible. For online scoring, use range(len(offsets)).
    """
    spans = list(NUMBER.finditer(text))
    keep = bytearray(len(text))
    for match in [*spans, *SYMBOL.finditer(text), *FRACTION.finditer(text), *COMMAND.finditer(text)]:
        # Keep the delimiter so deleting a space cannot turn \times into \timestext.
        end = min(len(text), match.end() + int(match.re is COMMAND))
        keep[match.start():end] = b"\1" * (end - match.start())

    # Map gaps to tokens once. Protect both pieces when a Unicode character spans two IDs.
    owner = [-1] * len(text)
    locked = set()
    for i, (a, b) in enumerate(offsets):
        if not 0 <= a < b <= len(text):
            raise ValueError("invalid tokenizer offsets")
        if any(keep[a:b]):
            locked.add(i)
        if owner[a] >= 0:
            locked.update((i, owner[a]))
        owner[a:b] = [i] * (b - a)
    if -1 in owner:
        raise ValueError("incomplete tokenizer offsets")

    # Never let two distinct numbers become 12 or 1.2 by erasing their context.
    rank = {i: j for j, i in enumerate(order)}
    for left, right in zip(spans, spans[1:]):
        gap = range(left.end(), right.start())
        separators = {owner[k] for k in gap if text[k] not in ".,:"}
        if not separators:
            locked.update(owner[k] for k in gap)
        elif locked.isdisjoint(separators):
            locked.add(max(separators, key=rank.__getitem__))
    return locked
