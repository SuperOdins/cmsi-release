"""Numeric answer in a single \\boxed{} expression."""
import re
from decimal import Decimal


def boxed_num(text):
    BOX = r"\\+boxed\s*\{"
    NUM = r"-?(\d{1,3}(,\d{3})+|\d+)(\.\d+)?"
    kept = []
    for m in re.finditer(BOX, text, re.I):
        i = j = m.end()
        depth = 1
        while j < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            j += 1
        inner = None if depth else text[i:j - 1].strip()
        if inner != "":
            kept.append(inner)
    if len(kept) != 1 or kept[0] is None:
        return None
    s = re.sub(r"^\\?\$\s*", "", kept[0]).rstrip(".").strip()
    if not re.fullmatch(NUM, s):
        return None
    return Decimal(s.replace(",", ""))


def correct(text, gold) -> bool:
    v = boxed_num(text)
    return v is not None and v == Decimal(str(gold))
