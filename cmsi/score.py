"""Validity, correctness, constraint checks, J, P, and reward for one response."""
from decimal import Decimal

from cmsi.boxed import boxed_num
from cmsi.content import content_text, finished
from cmsi.degen import degenerate
from cmsi.lastbox import last_box_num
from cmsi.mif import JUDGE_VERSION, judge_official, judge_strict
from cmsi.specgen import bind_question

REWARD_VERSION = "math_strict_v3"
REWARD_LASTBOX = "math_strict_v3_lastbox"
REWARD_RULES = {REWARD_VERSION: boxed_num, REWARD_LASTBOX: last_box_num}


def score_row(tok, ids, row, protocol, reward_version=REWARD_VERSION) -> dict:
    if protocol not in ("self", "restate"):
        raise SystemExit("PROTOCOL_NOT_ALLOWED")
    if reward_version not in REWARD_RULES:
        raise SystemExit("REWARD_VERSION_NOT_ALLOWED")
    if not isinstance(ids, (list, tuple)) or any(type(i) is not int for i in ids):
        raise TypeError("ids는 int의 list여야 한다 (torch 텐서는 .tolist() 뒤에 넘긴다)")
    cids = row["ids"]
    kwargs = row["kwargs"]
    question = row["question"]
    prompt = row["prompt"]
    answer = row["answer"]
    k = row["k"]
    if type(k) is not int or len(cids) != k or len(kwargs) != k:
        raise SystemExit("K_SPEC_MISMATCH")
    bound = bind_question(cids, kwargs, question)
    text = content_text(tok, ids)
    fin = finished(ids)
    deg = degenerate(text, cids, prompt=prompt, question=question)
    strict, lang_ok = judge_strict(text, cids, bound)
    official = judge_official(text, cids, bound)
    num = REWARD_RULES[reward_version](text)
    a = num is not None and num == Decimal(str(answer))
    has_box = num is not None
    has_tag = any(t in text for t in ("<think>", "</think>", "<answer>", "</answer>"))
    v = fin and not deg and lang_ok
    if k >= 1:
        p = all(strict)
        vp = v and p
        j = v and a and p
    else:
        p = vp = j = None
    return {"V": v, "A": a, "P": p, "VP": vp, "J": j, "strict": strict,
            "official": official, "k": k, "finished": fin, "degenerate": deg,
            "lang_ok": lang_ok, "boxed": has_box, "has_tag": has_tag,
            "prompt_protocol": protocol, "judge_version": JUDGE_VERSION,
            "reward_version": reward_version}


def reward_v3(score) -> float:
    k = score["k"]
    strict = score["strict"]
    if type(k) is not int or len(strict) != k:
        raise SystemExit("K_SPEC_MISMATCH")
    if not (score["V"] and score["A"]):
        return 0.0
    if k == 0:
        return 1.0
    return sum(strict) / k
