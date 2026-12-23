"""Prompt text: question, constraint descriptions, and answer instruction."""
from cmsi.mathif import load

HINT = " Put your final answer within \\boxed{}."
CAP_HINT = " PUT YOUR FINAL ANSWER WITHIN \\BOXED{}."
RESTATE = "\n\nBefore answering, re-read these instructions: "


def render_prompt(question, ids, kwargs, protocol="self") -> str:
    if protocol not in ("self", "restate"):
        raise ValueError(f"protocol {protocol!r}: self, restate만 받는다. mathif_raw는 render_mathif_raw(item)를 쓴다")
    if protocol == "restate" and len(ids) == 0:
        raise ValueError("restate는 k=0 행에 쓰지 않는다")
    registry = load()
    joined = " ".join(
        registry[iid](iid).build_description(**{a: v for a, v in kw.items() if v})
        for iid, kw in zip(ids, kwargs, strict=True))
    text = question + (" " + joined if len(ids) else "") + (CAP_HINT if "change_case:english_capital" in ids else HINT)
    return text + RESTATE + joined if protocol == "restate" else text


def render_mathif_raw(item) -> str:
    cot = "Let's think step by step and output the final answer within \\boxed{}."
    return item["question"] + cot + " ".join(item["constraint_desc"])
