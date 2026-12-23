"""Token spans copied from the question or the prompt."""
import re


def norm_spans(s) -> list:
    return [(m.start(), m.end(), m.group().lower()) for m in re.finditer(r"[A-Za-z0-9]+", s)]


def norm(s) -> list:
    return [t for _, _, t in norm_spans(s)]


def covered_idx(resp, P, n=8) -> set:
    w, g = norm(resp), norm(P)
    grams = {tuple(g[i:i + n]) for i in range(len(g) - n + 1)}
    hit = set()
    for i in range(len(w) - n + 1):
        if tuple(w[i:i + n]) in grams:
            hit.update(range(i, i + n))
    return hit
