"""Answer extraction from the last non-empty \\boxed{} expression (Section 3.2)."""
import re

from cmsi.boxed import boxed_num

BOX = r"\\+boxed\s*\{"


def last_box_num(text):
    for m in reversed(list(re.finditer(BOX, text, re.I))):
        i = j = m.end()
        depth = 1
        while j < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            j += 1
        if depth:
            return None
        if text[i:j - 1].strip():
            return boxed_num(text[m.start():])
    return None
