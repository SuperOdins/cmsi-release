"""Acceptance rule for teacher responses used as supervised targets."""
from cmsi.boxed import correct
from cmsi.content import MARKERS, content_text, finished
from cmsi.degen import degenerate
from cmsi.mif import judge_strict
from cmsi.specgen import bind_question


def teacher_parts(tok, ids, row) -> dict:
    if not isinstance(ids, (list, tuple)) or any(type(i) is not int for i in ids):
        raise TypeError("ids는 Python int의 list 또는 tuple이어야 한다 (torch 텐서는 .tolist() 뒤에 넘긴다)")
    cids, kwargs, question, prompt, gold = row["ids"], row["kwargs"], row["question"], row["prompt"], row["answer"]
    bound = bind_question(cids, kwargs, question)
    text = content_text(tok, ids)
    fin = finished(ids)
    clean = MARKERS.isdisjoint(ids)
    deg = degenerate(text, cids, prompt=prompt, question=question)
    lang_ok = judge_strict(text, cids, bound)[1]
    cor = correct(text, gold)
    return {"finished": fin, "marker_free": clean, "degenerate": deg, "lang_ok": lang_ok, "correct": cor}


def teacher_accept(tok, ids, row) -> bool:
    p = teacher_parts(tok, ids, row)
    return p["finished"] and not p["degenerate"] and p["lang_ok"] and p["correct"] and p["marker_free"]
