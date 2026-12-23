"""Response text used for scoring, stop tokens, and removed marker tokens."""
STOP = frozenset({151645, 151643})
MARKERS = frozenset({151665, 151666})


def content_text(tok, ids, marker_mask=MARKERS) -> str:
    inside = False
    kept = []
    for i in ids:
        if i in marker_mask:
            inside = not inside
        elif not inside:
            kept.append(i)
    return tok.decode(kept, skip_special_tokens=True).rstrip("\ufffd")


def finished(ids) -> bool:
    return len(ids) > 0 and ids[-1] in STOP
