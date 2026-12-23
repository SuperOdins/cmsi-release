"""Degenerate-response rule: repetition and question copying (Section 3.2)."""
import re
from fractions import Fraction

from .copyspan import covered_idx, norm, norm_spans


def deg_fields(text, ids, prompt, question) -> dict:
    q = norm(question)
    if len(q) == 0:
        raise ValueError("nq = 0: question has no [A-Za-z0-9] token")
    nq = len(q)
    rp = "combination:repeat_prompt" in ids
    spans = norm_spans(text)
    toks = [t for _, _, t in spans]
    head = 0
    if rp:
        p = norm(prompt)
        h = 0
        while h < min(len(toks), len(p)) and toks[h] == p[h]:
            h += 1
        if h >= nq:
            head = h
    rest = text[spans[head - 1][1]:] if head else text
    w = rest.split()[-150:]
    g = [" ".join(w[i:i + 8]) for i in range(max(0, len(w) - 8))]
    rep8 = len(set(g)) / len(g) if g else None
    full = tail = None
    u = [re.sub(r"\d+", "<num>", t.lower()) for t in rest.split()]
    if len(u) >= 32:
        ratios = []
        for seq in (u, u[-150:]):
            g4 = [tuple(seq[i:i + 4]) for i in range(len(seq) - 3)]
            ratios.append(len(set(g4)) / len(g4))
        full, tail = ratios
    copies = 0
    i = 0
    while i + nq <= len(toks):
        if toks[i:i + nq] == q:
            copies += 1
            i += nq
        else:
            i += 1
    covered = len(covered_idx(text, prompt if rp else question))
    return {"deg_rep8": rep8, "deg_4g_full": full, "deg_4g_tail": tail, "deg_copies": copies, "deg_covered": covered}


def degenerate(text, ids, prompt, question) -> bool:
    REPEAT_OK = ("copy:",)
    f = deg_fields(text, ids, prompt, question)
    rp = "combination:repeat_prompt" in ids
    nq = len(norm(question))
    pt = norm(prompt)
    np_ = len(pt)
    if not any(j.startswith(REPEAT_OK) for j in ids):
        if f["deg_rep8"] is not None and Fraction(f["deg_rep8"]) < Fraction(1, 2):
            return True
        for k in ("deg_4g_full", "deg_4g_tail"):
            if f[k] is not None and Fraction(f[k]) < Fraction(1, 4):
                return True
    allow = np_ if rp else nq
    if f["deg_copies"] >= 2:
        return True
    if 2 * (f["deg_covered"] - allow) >= nq:
        return True
    if not rp and np_ > nq:
        rt = norm(text)
        for j in range(len(rt) - np_ + 1):
            if rt[j] == pt[0] and rt[j:j + np_] == pt:
                return True
    return False
